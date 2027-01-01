import argparse
import contextlib
import gc
import itertools
import json
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import shared_memory
from typing import List, Optional, Tuple, Union

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
from reproject import reproject_interp
from shapely.geometry import Polygon
from skimage.transform import AffineTransform, warp
from tqdm import tqdm

from lib.config_validation import ConfigError, load_extract_config
from lib.extract_benchmark import ExtractBenchmark, default_benchmark_path
from lib.extract_png_worker import PERCENTILE_WHITE_FULL_FOR_MIRROR_SKIP, ProcessingConfig, get_normalized_images, unpack_and_run_worker_from_normalized
from paths import EXTRACTED_PNG_DIR

DEFAULT_MATCHING_PARAMS = {"detection_sigma": 1.0, "min_area": 4, "max_control_points": 150}


@dataclass
class NormalizeConfig:
    stretch_function: str = "AsinhStretch"
    interval_function: str = "ZScaleInterval"


def load_fits_data(fits_path: str, index: int = 1) -> np.ndarray:
    with fits.open(fits_path) as hdul:
        data = hdul[index].data
    data = np.nan_to_num(data, nan=0.0)
    dtype_kind = data.dtype.kind
    native_float32_dtype = np.dtype(f"={dtype_kind}4")
    data = data.astype(native_float32_dtype, copy=True)
    return np.ascontiguousarray(data)


def apply_transormation(source_data, transformation_params, output_shape):  # ???
    tform = AffineTransform(matrix=transformation_params)
    transformed_data = warp(source_data, inverse_map=tform.inverse, preserve_range=True, output_shape=output_shape, cval=0)
    return transformed_data


def _get_wcs_footprint_polygon(filepath: str, hdu_index=1) -> Optional[Polygon]:
    """Helper function to get the sky footprint of a FITS file as a Shapely Polygon."""
    try:
        with fits.open(filepath) as hdul:
            wcs = WCS(hdul[hdu_index].header)
            # calc_footprint returns the RA/Dec of the corners
            footprint = wcs.calc_footprint()
            return Polygon(footprint)
    except Exception as e:
        print(f"Warning: Could not get WCS footprint for {filepath}. Skipping. Error: {e}")
        return None


def find_optimal_reference_image(dict_to_process: dict, hdu_index: int = 1) -> Optional[str]:
    """Finds the optimal reference image by first identifying the highest resolution group,
    then finding the image with the best geometric overlap within that group.

    Args:
        dict_to_process (dict): The input dictionary containing filepaths.
        hdu_index (int): The index of the HDU containing the science data and WCS.

    Returns:
        str: The filepath of the optimal reference FITS file.

    """
    filepaths = list(dict_to_process["fits_files"].keys())
    if not filepaths:
        return None
    print("--- 1. Identifying Highest Resolution Group ---")
    # Calculate pixel scale for every image
    scales = {}
    for filepath in filepaths:
        try:
            with fits.open(filepath) as hdul:
                wcs = WCS(hdul[hdu_index].header)
                if not wcs.is_celestial:
                    continue
                # proj_plane_pixel_scales returns scale in degrees/pixel
                pixel_scale = np.mean(proj_plane_pixel_scales(wcs))
                scales[filepath] = pixel_scale
                print(f"  - '{os.path.basename(filepath)}': Scale={pixel_scale * 3600:.4f} arcsec/pixel")
        except Exception:
            continue
    if not scales:
        print("Error: Could not determine pixel scales for any images.")
        return None
    # Find the maximum scale (lowest resolution) and identify all candidates
    max_pixel_scale = max(scales.values())
    lowest_res_candidates = [path for path, scale in scales.items() if np.isclose(scale, max_pixel_scale)]
    print(f"\nFound {len(lowest_res_candidates)} candidate(s) at lowest resolution (~{max_pixel_scale * 3600:.4f} arcsec/pixel).")
    if len(lowest_res_candidates) == 1:
        best_reference_path = lowest_res_candidates[0]
        print(f"Optimal reference is the sole lowest-resolution image: '{os.path.basename(best_reference_path)}'")
        return best_reference_path
    # Optimizing Within the High-Resolution Group ---
    print("\n--- 2. Finding Best Overlap Within Lowest-Res Group ---")
    # Pre-calculate footprints for the candidates
    footprints = {path: _get_wcs_footprint_polygon(path, hdu_index) for path in lowest_res_candidates}
    overlap_scores = {}
    for candidate_path in lowest_res_candidates:
        candidate_poly = footprints[candidate_path]
        if candidate_poly is None:
            continue
        total_overlap_area = 0.0
        for other_path in lowest_res_candidates:
            if candidate_path == other_path:
                continue
            other_poly = footprints[other_path]
            if other_poly is None:
                continue
            total_overlap_area += candidate_poly.intersection(other_poly).area
        overlap_scores[candidate_path] = total_overlap_area
        print(f"  - Overlap score for {os.path.basename(candidate_path)}: {total_overlap_area:.4f}")
    if not overlap_scores:
        print("Error: Could not calculate overlap scores. Returning first candidate.")
        return lowest_res_candidates[0]
    best_reference_path = max(overlap_scores, key=overlap_scores.get)
    print(f"Optimal reference is '{os.path.basename(best_reference_path)}' (best overlap in low-res group).")
    return best_reference_path


def setup_alignment_reference(dict_to_process: dict):  # return?
    """Finds the best reference FITS file and returns its path, header, and data shape.

    Args:
        dict_to_process (dict): The input dictionary containing FITS file info.

    Returns:
        tuple: A tuple containing (best_ref_filepath, reference_header, reference_shape),
               or (None, None, None) if it fails.
    """
    print("--- 1. Setting Up Alignment Reference ---")
    best_ref_filepath = find_optimal_reference_image(dict_to_process)
    if best_ref_filepath is None:
        print("Error: Could not determine a reference image.")
        return None, None, None
    print(f"Using '{os.path.basename(best_ref_filepath)}' as the reference for alignment.")
    # Get the primary science HDU index for the reference file
    ref_hdu_index = dict_to_process["fits_files"][best_ref_filepath]["fits_indices"][0]
    with fits.open(best_ref_filepath) as ref_hdul:
        reference_header = ref_hdul[ref_hdu_index].header
        reference_shape = ref_hdul[ref_hdu_index].data.shape
    return best_ref_filepath, reference_header, reference_shape


def find_best_reference_image(transformations):  # np.ndarray?
    """Finds the most central image to use as a reference frame, handling
    both dictionary and NumPy array transformation types.

    Args:
        transformations (dict): A nested dictionary of transformation parameters.

    Returns:
        str: The filepath of the best reference image.

    """
    centrality_scores = {}
    filepaths = list(transformations.keys())
    for ref_path in filepaths:
        total_distance = 0
        for other_path in filepaths:
            if ref_path == other_path:
                continue
            params = transformations[other_path].get(ref_path)
            tx, ty = None, None
            if isinstance(params, dict) and "translation" in params:
                tx, ty = params["translation"]
            elif isinstance(params, np.ndarray) and params.shape == (3, 3):
                # Translation in x is the 3rd element of the 1st row
                tx = params[0, 2]
                # Translation in y is the 3rd element of the 2nd row
                ty = params[1, 2]
            if tx is not None and ty is not None:
                distance = np.sqrt(tx**2 + ty**2)
                total_distance += distance
            else:
                print(f"Warning: Could not extract translation from {other_path} to {ref_path}")
                total_distance += np.inf
        centrality_scores[ref_path] = total_distance
    if not centrality_scores:
        return None
    print("\nCentrality Scores (lower is better):")
    for path, score in centrality_scores.items():
        filename = path.split("/")[-1]
        print(f"  - {filename:<45}: {score:.2f}")
    best_reference = min(centrality_scores, key=centrality_scores.get)
    return best_reference


def _collect_tasks_from_loaded_param_set(loaded_param_set: dict, output_dir: str, overwrite: bool) -> List[ProcessingConfig]:
    mirror_options = loaded_param_set.get("mirror_white_overflow", [False])
    all_params = itertools.product(
        loaded_param_set["percentile_black"],
        loaded_param_set["percentile_white"],
        loaded_param_set["background_color"],
        loaded_param_set["replace_below_black"],
        loaded_param_set["replace_above_white"],
        loaded_param_set["stretch_function"],
        loaded_param_set["interval_function"],
        mirror_options,
    )
    valid_params = [p for p in all_params if p[1] > p[0]]
    tasks_to_run: List[ProcessingConfig] = []
    for params_tuple in valid_params:
        p_b, p_w, bg, r_bb, r_aw, stretch_fn, interval_fn, mirror_bool = params_tuple
        if mirror_bool and p_w == PERCENTILE_WHITE_FULL_FOR_MIRROR_SKIP:
            continue
        config = ProcessingConfig(percentile_black=p_b, percentile_white=p_w, background_color=bg, replace_below_black=r_bb, replace_above_white=r_aw, stretch_function=stretch_fn, interval_function=interval_fn, mirror_white_overflow=mirror_bool)
        suffix = "_mir" if mirror_bool else ""
        filename = f"b{p_b}_w{p_w}_nan{bg}_bb{r_bb}_aw{r_aw}_{stretch_fn[:-7]}_{interval_fn[:-8]}{suffix}.png"
        full_outpath = os.path.join(output_dir, filename)
        if overwrite or not os.path.exists(full_outpath):
            tasks_to_run.append(config)
    return tasks_to_run


def _run_stretch_interval_groups_cpu(
    tasks_to_run: List[ProcessingConfig],
    data_to_process: np.ndarray,
    output_dir: str,
    bench: Optional[ExtractBenchmark],
) -> None:
    by_stretch_interval: dict[Tuple[str, str], List[ProcessingConfig]] = defaultdict(list)
    for cfg in tasks_to_run:
        by_stretch_interval[(cfg.stretch_function, cfg.interval_function)].append(cfg)
    float32_dtype = np.dtype(np.float32)
    with ProcessPoolExecutor() as executor:
        with tqdm(total=len(tasks_to_run), desc="   -> Generating PNGs") as pbar:
            for (stretch_fn, interval_fn), group_configs in by_stretch_interval.items():
                t_norm = time.perf_counter()
                normalized_float32 = get_normalized_images(data_to_process, stretch_fn, interval_fn).astype(np.float32)
                if bench:
                    bench.record(
                        "astropy_image_normalize",
                        time.perf_counter() - t_norm,
                        f"{stretch_fn}/{interval_fn} variants={len(group_configs)}",
                    )
                shm_norm = shared_memory.SharedMemory(create=True, size=normalized_float32.nbytes)
                shm_norm_arr = np.ndarray(normalized_float32.shape, dtype=np.float32, buffer=shm_norm.buf)
                shm_norm_arr[:] = normalized_float32[:]
                group_tasks = [(cfg, output_dir, shm_norm.name, normalized_float32.shape, float32_dtype) for cfg in group_configs]
                t_pool = time.perf_counter()
                try:
                    for _ in executor.map(unpack_and_run_worker_from_normalized, group_tasks):
                        pbar.update(1)
                finally:
                    shm_norm.close()
                    shm_norm.unlink()
                if bench:
                    bench.record(
                        "process_pool_rescale_png",
                        time.perf_counter() - t_pool,
                        f"{stretch_fn}/{interval_fn} variants={len(group_configs)}",
                    )


def process_and_save_pngs(
    data_to_process,
    processing_params: Union[str, dict],
    output_dir: str,
    overwrite: bool = False,
    bench: Optional[ExtractBenchmark] = None,
) -> None:
    """Takes a single FITS data array and generates all specified PNG variants.

    Args:
        data_to_process (np.ndarray): The aligned FITS data.
        processing_params (list): A list of processing parameter sets (dicts or JSON paths).
        output_dir (str): The directory to save the generated PNG files.
        overwrite (bool): Whether to overwrite existing files.

    """
    for param_item in processing_params:
        print(param_item)
        loaded_param_set = param_item
        if isinstance(param_item, str) and param_item.endswith(".json"):
            with open(param_item, "r", encoding="utf-8") as f:
                loaded_param_set = json.load(f)
        if not isinstance(loaded_param_set, dict):
            print(f"Warning: Invalid processing parameter set found. Skipping: {loaded_param_set}")
            continue
        tasks_to_run = _collect_tasks_from_loaded_param_set(loaded_param_set, output_dir, overwrite)
        if not tasks_to_run:
            print("   -> All PNGs already exist. Skipping generation.")
            continue
        _run_stretch_interval_groups_cpu(tasks_to_run, data_to_process, output_dir, bench)


def process_dictionary_wcs(
    dict_to_process: dict,
    outpath: Optional[str] = None,
    no_matching: bool = False,
    overwrite: bool = False,
    bench: Optional[ExtractBenchmark] = None,
) -> None:
    """Processes a dictionary of FITS files, aligning them using WCS and generating PNGs."""
    if outpath is None:
        outpath = EXTRACTED_PNG_DIR
    best_ref_filepath, reference_header, reference_shape = (None, None, None)
    if not no_matching:
        with contextlib.nullcontext() if bench is None else bench.span("alignment_setup"):
            best_ref_filepath, reference_header, reference_shape = setup_alignment_reference(dict_to_process)
        if best_ref_filepath is None:
            return  # Abort if reference setup failed
    print("\n--- 2. Processing and Aligning Individual Files ---")
    for filepath, params in dict_to_process["fits_files"].items():
        print(f"Processing {os.path.basename(filepath)}")
        observation_name = os.path.basename(filepath).split("_")[0]
        dirname = os.path.basename(filepath).split(".")[0]
        image_output_dir = os.path.join(outpath, observation_name, dirname)
        os.makedirs(image_output_dir, exist_ok=True)
        for index in params["fits_indices"]:
            data_to_process = None
            is_reference = filepath == best_ref_filepath
            t_io = time.perf_counter()
            if no_matching or is_reference:
                print(f"  -> Loading HDU {index} directly.")
                data_to_process = load_fits_data(filepath, index)
            else:
                print(f"  -> Reprojecting HDU {index} to reference...")
                with fits.open(filepath) as src_hdul:
                    data_to_process, _ = reproject_interp(src_hdul[index], reference_header, shape_out=reference_shape)
            if bench:
                bench.record(
                    "load_or_reproject",
                    time.perf_counter() - t_io,
                    f"{os.path.basename(filepath)} HDU{index}",
                )
            if data_to_process is not None:
                process_and_save_pngs(data_to_process, params["processing_params"], image_output_dir, overwrite, bench)
                del data_to_process
                gc.collect()
            else:
                print(f"ERROR: Failed to load or align data for HDU {index}. Skipping.")
    print("\nProcessing complete.")


def main(
    input_json: str,
    outdir: Optional[str] = None,
    no_matching: bool = False,
    overwrite: bool = False,
    bench: Optional[ExtractBenchmark] = None,
) -> None:
    dict_to_process = load_extract_config(input_json)
    process_dictionary_wcs(dict_to_process, outdir, no_matching, overwrite, bench)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input_json", type=str)
    parser.add_argument("--outdir", required=False, type=str)
    parser.add_argument("--no_matching", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--benchmark", nargs="?", const="", default=None, metavar="FILE", help="Write step timings to FILE (default: outputs/benchmark/extract_cpu_<timestamp>.txt).")
    args = parser.parse_args()
    bench: Optional[ExtractBenchmark] = None
    bench_path: Optional[str] = None
    if args.benchmark is not None:
        bench_path = args.benchmark if args.benchmark else default_benchmark_path("cpu")
        bench = ExtractBenchmark("extract_png_from_fits (CPU)")
    try:
        main(args.input_json, args.outdir, args.no_matching, args.overwrite, bench)
    except ConfigError as exc:
        parser.error(str(exc))
    if bench is not None and bench_path is not None:
        bench.write_report(bench_path, input_json=args.input_json, argv=sys.argv)
        print(f"Benchmark report written to {bench_path}")
