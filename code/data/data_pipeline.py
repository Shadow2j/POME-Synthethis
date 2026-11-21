"""
Data Pipeline & Resampling Module for POME Microalgae Cultivation Data.

Features:
- Memory-efficient streaming chunked reader for large CSV files (e.g., no_treatment.csv ~400MB).
- 15-minute time-series resampling (Mean for continuous states, Sum for discrete dosing actions).
- Metadata annotation (run_id, is_treatment).
- State-action transition pair formulation: (s_t, a_t) -> Δs_{t+1}.
- Leave-One-Run-Out (LORO) cross-validation splitter and fitted standardizer.
"""

import os
import glob
from typing import Dict, List, Tuple, Generator, Optional
import numpy as np
import pandas as pd
import torch

from config import (
    Config,
    STATE_FEATURES,
    ACTION_FEATURES,
    DOSING_ACTIONS,
    CONTINUOUS_VARIABLES,
    TIMESTAMP_COL,
)


def is_synthetic_path(path: Optional[str]) -> bool:
    """True if path is a folder of generated data ('data/', 'data_sintetis/'), or inside one."""
    if not path:
        return False
    resolved = os.path.abspath(path)
    for folder in ("data", "data_sintetis"):
        root = os.path.abspath(folder)
        if resolved == root or resolved.startswith(root + os.sep):
            return True
    return False


def standardize_column_name(col: str) -> str:
    """
    Maps raw Indonesian/IoT sensor column headers with units to standardized feature names.
    Supports both real experimental dataset headers (K01-K16) and synthetic/mock headers.
    """
    c = str(col).lower().strip()
    if c == "timestamp":
        return "timestamp"
    if "kultivasi" in c:
        return "kultivasi"
    if "hari_ke" in c:
        return "hari_ke"

    # Dosing action variables (Pump additions in mL)
    if "pump1" in c or "nahco3" in c or "sodium bikarbonat" in c or "bikarbonat" in c:
        return "nahco3_dose"
    if "pump3" in c or "microalgae" in c or "mikroalga" in c:
        return "algae_dose"
    if "pump2" in c or "molase" in c or "molasses" in c:
        return "molasses_dose"

    # Continuous action variables
    if "aerasi" in c or "aerator" in c or "airflow" in c:
        return "aeration_level"

    # Environmental context variables (Unit 2 / ambient)
    if "2_temp" in c or "suhu udara" in c or c == "air_temp":
        return "air_temp"
    if "2_humidity" in c or "kelembapan" in c or c == "humidity":
        return "humidity"
    if "1_irradiance" in c or "irradiance" in c or "solar_radiation" in c or "intensitas cahaya" in c:
        return "solar_radiation"

    # Water quality continuous variables (Unit 1)
    if "1_temp" in c or "temp_air" in c or "suhu air" in c or c == "water_temp":
        return "water_temp"
    if "1_nh3" in c or "nh3 terlarut" in c or c == "nh3" or "amonia" in c:
        return "nh3"
    if "cod" in c:
        return "cod"
    if "bod" in c:
        return "bod"
    if "toc" in c:
        return "toc"
    if "tss" in c:
        return "tss"
    if "tds" in c:
        return "tds"
    if "do (" in c or c.startswith("do") or "1_do" in c:
        return "do"
    if c == "ph" or "1_ph" in c:
        return "ph"

    # Additional bioprocess measurements (optional extensions)
    if "biomassa" in c:
        return "biomass"
    if "od680" in c:
        return "od680"
    if "lampu (pwm%)" in c or "lampu_pwm" in c:
        return "light_pwm"
    if "lampu (lux)" in c:
        return "light_lux"
    if "2_light" in c:
        return "ambient_light"
    if "bga" in c:
        return "bga"
    if "turbidity" in c:
        return "turbidity"

    return c


class DataPipeline:
    def __init__(self, config: Config = Config()):
        self.config = config

    def read_and_resample_chunked(
        self,
        file_path: str,
        run_id: str,
        is_treatment: int
    ) -> pd.DataFrame:
        """
        Reads a high-frequency CSV file in chunks and performs exact 15-minute resampling
        without memory spikes.
        
        Mathematical Aggregation:
        - Continuous variables: Weighted average using sum(x) / count(x) across chunks.
        - Dosing actions: Cumulative sum of additions per 15-min window.
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        print(f"[DataPipeline] Reading '{file_path}' in chunks of {self.config.chunk_size:,} rows...")

        # Accumulators keyed by 15-minute timestamp
        acc_continuous_sum: Optional[pd.DataFrame] = None
        acc_continuous_count: Optional[pd.DataFrame] = None
        acc_dosing_sum: Optional[pd.DataFrame] = None

        total_raw_rows = 0

        # Read CSV in chunks with safe encoding fallback
        chunk_iter = pd.read_csv(
            file_path,
            chunksize=self.config.chunk_size,
            low_memory=False,
            encoding="utf-8",
            encoding_errors="replace"
        )

        for chunk_idx, chunk in enumerate(chunk_iter):
            total_raw_rows += len(chunk)
            
            # Map raw sensor columns to canonical feature names
            chunk.columns = [standardize_column_name(c) for c in chunk.columns]

            # Ensure timestamp column exists and parse to datetime
            if TIMESTAMP_COL not in chunk.columns:
                raise KeyError(f"Timestamp column '{TIMESTAMP_COL}' not found in {file_path}")
            
            chunk[TIMESTAMP_COL] = pd.to_datetime(chunk[TIMESTAMP_COL], errors="coerce")
            chunk = chunk.dropna(subset=[TIMESTAMP_COL])
            chunk = chunk.sort_values(by=TIMESTAMP_COL).set_index(TIMESTAMP_COL)

            # Ensure all required columns exist (fill missing with 0 for dosing, nan for continuous)
            for col in CONTINUOUS_VARIABLES:
                if col not in chunk.columns:
                    chunk[col] = np.nan
                else:
                    chunk[col] = pd.to_numeric(chunk[col], errors="coerce")

            for col in DOSING_ACTIONS:
                if col not in chunk.columns:
                    chunk[col] = 0.0
                else:
                    chunk[col] = pd.to_numeric(chunk[col], errors="coerce").fillna(0.0)

            # Chunk-level 15-min resampling
            # 1. Continuous: sum and count
            resampled_chunk_sum = chunk[CONTINUOUS_VARIABLES].resample(self.config.resample_interval).sum()
            resampled_chunk_count = chunk[CONTINUOUS_VARIABLES].resample(self.config.resample_interval).count()

            # 2. Dosing actions: sum
            resampled_chunk_dose = chunk[DOSING_ACTIONS].resample(self.config.resample_interval).sum()

            # Accumulate across chunks
            if acc_continuous_sum is None:
                acc_continuous_sum = resampled_chunk_sum
                acc_continuous_count = resampled_chunk_count
                acc_dosing_sum = resampled_chunk_dose
            else:
                acc_continuous_sum = acc_continuous_sum.add(resampled_chunk_sum, fill_value=0.0)
                acc_continuous_count = acc_continuous_count.add(resampled_chunk_count, fill_value=0.0)
                acc_dosing_sum = acc_dosing_sum.add(resampled_chunk_dose, fill_value=0.0)

        if acc_continuous_sum is None or len(acc_continuous_sum) == 0:
            raise ValueError(f"No valid data parsed from {file_path}")

        # Compute exact weighted average for continuous variables: sum / count
        count_safe = acc_continuous_count.replace(0, np.nan)
        df_continuous = acc_continuous_sum / count_safe

        # Forward fill small missing gaps in continuous sensors (up to limit)
        df_continuous = df_continuous.interpolate(
            method="linear",
            limit=self.config.max_missing_interpolate_limit
        ).bfill().ffill()

        # Combine continuous + dosing
        df_resampled = pd.concat([df_continuous, acc_dosing_sum], axis=1)

        # Metadata annotation
        df_resampled["run_id"] = run_id
        df_resampled["is_treatment"] = is_treatment
        df_resampled = df_resampled.reset_index()

        print(
            f"[DataPipeline] Finished '{run_id}': {total_raw_rows:,} raw rows "
            f"resampled to {len(df_resampled):,} intervals (15-min)."
        )
        return df_resampled

    def read_and_resample_gabungan(
        self,
        file_path: str,
        exclude_runs: Optional[List[str]] = None
    ) -> List[pd.DataFrame]:
        """
        Reads a unified CSV containing multiple kultivasi runs (e.g., GABUNGAN_sensor_menit.csv)
        and resamples each run individually to exact 15-minute intervals.
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Combined dataset file not found: {file_path}")

        print(f"[DataPipeline] Ingesting combined cultivation file: '{file_path}'...")
        df_raw = pd.read_csv(file_path, low_memory=False, encoding="utf-8", encoding_errors="replace")
        df_raw.columns = [standardize_column_name(c) for c in df_raw.columns]

        if TIMESTAMP_COL not in df_raw.columns:
            raise KeyError(f"Timestamp column '{TIMESTAMP_COL}' missing in {file_path}")

        df_raw[TIMESTAMP_COL] = pd.to_datetime(df_raw[TIMESTAMP_COL], errors="coerce")
        df_raw = df_raw.dropna(subset=[TIMESTAMP_COL])

        resampled_runs = []
        exclude_set = set(exclude_runs or [])

        # Group by kultivasi run
        if "kultivasi" in df_raw.columns:
            groups = [(f"kultivasi_{int(k)}", grp) for k, grp in df_raw.groupby("kultivasi")]
        else:
            run_name = os.path.splitext(os.path.basename(file_path))[0]
            groups = [(run_name, df_raw)]

        for run_id, group in groups:
            if run_id in exclude_set:
                print(f"[DataPipeline] Skipping excluded run: {run_id}")
                continue

            group = group.sort_values(by=TIMESTAMP_COL).set_index(TIMESTAMP_COL)

            # Ensure all required continuous features exist
            for col in CONTINUOUS_VARIABLES:
                if col not in group.columns:
                    group[col] = np.nan
                else:
                    group[col] = pd.to_numeric(group[col], errors="coerce")

            for col in DOSING_ACTIONS:
                if col not in group.columns:
                    group[col] = 0.0
                else:
                    group[col] = pd.to_numeric(group[col], errors="coerce").fillna(0.0)

            # 15-min resampling: mean for continuous, sum for dosing
            df_cont = group[CONTINUOUS_VARIABLES].resample(self.config.resample_interval).mean()
            df_cont = df_cont.interpolate(
                method="linear",
                limit=self.config.max_missing_interpolate_limit
            ).bfill().ffill()
            df_dose = group[DOSING_ACTIONS].resample(self.config.resample_interval).sum()

            df_resampled = pd.concat([df_cont, df_dose], axis=1)
            df_resampled["run_id"] = run_id
            df_resampled["is_treatment"] = 1
            df_resampled = df_resampled.reset_index()

            print(
                f"[DataPipeline] Processed '{run_id}': {len(group):,} raw records "
                f"-> {len(df_resampled):,} intervals (15-min)."
            )
            resampled_runs.append(df_resampled)

        return resampled_runs

    def load_all_runs(
        self,
        treatment_dir: Optional[str] = None,
        control_path: Optional[str] = None,
        exclude_runs: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Loads and resamples all available runs:
        Supports:
        1. Unified CSV file (e.g. Dataset/Data Kultivasi Mikroalga K1-16/gabungan/GABUNGAN_sensor_menit.csv).
        2. Per-cultivation folder with K01..K16 subfolders (e.g. Dataset/Data Kultivasi Mikroalga K1-16/per_kultivasi).
        3. Directory containing individual kultivasi_*.csv files (legacy mock).
        4. Optional control run file (e.g. no_treatment.csv).
        """
        # Auto-resolve paths if not specified or not found
        if treatment_dir is None or not os.path.exists(treatment_dir):
            default_candidates = [
                "Dataset/Data Kultivasi Mikroalga K1-16/gabungan/GABUNGAN_sensor_menit.csv",
                "Dataset/Data Kultivasi Mikroalga K1-16/per_kultivasi",
                "Dataset/Data Kultivasi Mikroalga K1-16/gabungan/GABUNGAN_sensor_jam.csv",
                "Dataset/DATA/3_PerKultivasi",
                "data"
            ]
            for candidate in default_candidates:
                if os.path.exists(candidate):
                    treatment_dir = candidate
                    print(f"[DataPipeline] Auto-resolved dataset path to: '{treatment_dir}'")
                    break

        if control_path is None:
            # Synthetic control is only valid alongside synthetic treatment runs;
            # never let it leak into a real-data training set.
            if is_synthetic_path(treatment_dir):
                ctrl_candidates = ["data/no_treatment.csv"]
            else:
                ctrl_candidates = [
                    "Dataset/DATA/2_Treatment_NoTreatment/no_treatment.csv",
                    "no_treatment.csv"
                ]
            for candidate in ctrl_candidates:
                if os.path.exists(candidate):
                    control_path = candidate
                    break

        for source in (treatment_dir, control_path):
            if is_synthetic_path(source):
                print(f"[DataPipeline] PERINGATAN: sumber '{source}' adalah data SINTETIS, bukan data lab.")

        all_dfs = []
        exclude_set = set(exclude_runs or [])

        # 1. Load control file if present
        if control_path and os.path.exists(control_path):
            if "no_treatment" not in exclude_set:
                df_ctrl = self.read_and_resample_chunked(
                    file_path=control_path,
                    run_id="no_treatment",
                    is_treatment=0
                )
                all_dfs.append(df_ctrl)
        else:
            if control_path:
                print(f"[DataPipeline] Warning: Control file '{control_path}' not found. Continuing without control.")

        # 2. Ingest treatment runs
        if treatment_dir is None or not os.path.exists(treatment_dir):
            raise FileNotFoundError("Could not find any cultivation data. Please provide a valid path to dataset CSV or directory.")

        # Case A: treatment_dir is a unified single CSV file (e.g. GABUNGAN_sensor_menit.csv)
        if os.path.isfile(treatment_dir):
            gabungan_dfs = self.read_and_resample_gabungan(treatment_dir, exclude_runs=exclude_runs)
            all_dfs.extend(gabungan_dfs)

        # Case B: treatment_dir is a directory
        elif os.path.isdir(treatment_dir):
            # Check for per_kultivasi subdirectories (K01, K02, etc.)
            subdirs = sorted([
                d for d in glob.glob(os.path.join(treatment_dir, "K*"))
                if os.path.isdir(d)
            ])
            if subdirs:
                print(f"[DataPipeline] Detected {len(subdirs)} cultivation subdirectories in '{treatment_dir}'.")
                for sdir in subdirs:
                    k_name = os.path.basename(sdir)
                    try:
                        k_num = int(k_name.upper().replace("K", ""))
                        run_name = f"kultivasi_{k_num}"
                    except ValueError:
                        run_name = k_name.lower()

                    if run_name in exclude_set:
                        print(f"[DataPipeline] Skipping excluded run: {run_name}")
                        continue

                    # Search for sensor csv (prefer minute, then 5detik, then any sensor file)
                    sensor_files = (
                        glob.glob(os.path.join(sdir, "*sensor_menit.csv")) or
                        glob.glob(os.path.join(sdir, "*sensor_5detik.csv")) or
                        glob.glob(os.path.join(sdir, "*sensor_*.csv"))
                    )
                    if sensor_files:
                        df_treat = self.read_and_resample_chunked(
                            file_path=sensor_files[0],
                            run_id=run_name,
                            is_treatment=1
                        )
                        all_dfs.append(df_treat)
            else:
                # Check for kultivasi_*.csv files in directory
                treatment_files = sorted(glob.glob(os.path.join(treatment_dir, "kultivasi_*.csv")))
                for fpath in treatment_files:
                    run_name = os.path.splitext(os.path.basename(fpath))[0]
                    if run_name in exclude_set:
                        continue
                    df_treat = self.read_and_resample_chunked(
                        file_path=fpath,
                        run_id=run_name,
                        is_treatment=1
                    )
                    all_dfs.append(df_treat)

        if not all_dfs:
            raise RuntimeError(f"No cultivation CSV files found in '{treatment_dir}'")

        combined_df = pd.concat(all_dfs, ignore_index=True)
        return combined_df

    def build_transitions(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Forms state-action transition pairs: (s_t, a_t) -> Δs_{t+1}
        where Δs_{t+1} = s_{t+1} - s_t.

        Crucial Constraints:
        1. Transitions must never cross boundaries between different run_id.
        2. Transitions must only link contiguous time steps (dt == 15 minutes).
        """
        print("[DataPipeline] Constructing (s_t, a_t) -> Delta_s_{t+1} transition pairs...")
        transition_rows = []

        for run_id, group in df.groupby("run_id"):
            group = group.sort_values(by=TIMESTAMP_COL).reset_index(drop=True)
            if len(group) < 2:
                continue

            timestamps = pd.to_datetime(group[TIMESTAMP_COL])
            expected_delta = pd.Timedelta(self.config.resample_interval)

            states = group[STATE_FEATURES].values
            actions = group[ACTION_FEATURES].values
            is_treatment = group["is_treatment"].values

            # Vectorized transition building with contiguous timestamp verification
            for t in range(len(group) - 1):
                dt = timestamps.iloc[t + 1] - timestamps.iloc[t]
                # Allow a small tolerance of +/- 1 minute for timestamp alignment
                if abs((dt - expected_delta).total_seconds()) > 60:
                    continue  # Discontinuous step (e.g. data gap), do not form transition

                s_t = states[t]
                a_t = actions[t]
                s_next = states[t + 1]
                delta_s = s_next - s_t

                row_dict = {
                    "run_id": run_id,
                    "is_treatment": is_treatment[t],
                    "timestamp": timestamps.iloc[t]
                }
                for i, col in enumerate(STATE_FEATURES):
                    row_dict[f"s_{col}"] = s_t[i]
                for i, col in enumerate(ACTION_FEATURES):
                    row_dict[f"a_{col}"] = a_t[i]
                for i, col in enumerate(STATE_FEATURES):
                    row_dict[f"delta_{col}"] = delta_s[i]

                transition_rows.append(row_dict)

        transitions_df = pd.DataFrame(transition_rows)
        print(f"[DataPipeline] Successfully constructed {len(transitions_df):,} transition tuples.")
        return transitions_df


class TransitionStandardizer:
    """
    Standardizer for States, Actions, and State Diffs (Δs).
    Must be fitted STRICTLY on the training fold to prevent data leakage in LORO.
    """
    def __init__(self, eps: float = 1e-8):
        self.eps = eps
        self.state_mean = None
        self.state_std = None
        self.action_mean = None
        self.action_std = None
        self.delta_mean = None
        self.delta_std = None

    def fit(self, transitions_df: pd.DataFrame):
        state_cols = [f"s_{col}" for col in STATE_FEATURES]
        action_cols = [f"a_{col}" for col in ACTION_FEATURES]
        delta_cols = [f"delta_{col}" for col in STATE_FEATURES]

        self.state_mean = transitions_df[state_cols].mean().values.astype(np.float32)
        self.state_std = transitions_df[state_cols].std().values.astype(np.float32) + self.eps

        self.action_mean = transitions_df[action_cols].mean().values.astype(np.float32)
        self.action_std = transitions_df[action_cols].std().values.astype(np.float32) + self.eps

        self.delta_mean = transitions_df[delta_cols].mean().values.astype(np.float32)
        self.delta_std = transitions_df[delta_cols].std().values.astype(np.float32) + self.eps

    def transform_input(self, s: np.ndarray, a: np.ndarray) -> np.ndarray:
        s_norm = (s - self.state_mean) / self.state_std
        a_norm = (a - self.action_mean) / self.action_std
        return np.concatenate([s_norm, a_norm], axis=-1).astype(np.float32)

    def transform_target(self, delta: np.ndarray) -> np.ndarray:
        return ((delta - self.delta_mean) / self.delta_std).astype(np.float32)

    def inverse_transform_target(self, norm_delta: np.ndarray) -> np.ndarray:
        return norm_delta * self.delta_std + self.delta_mean

    def inverse_transform_target_variance(self, norm_var: np.ndarray) -> np.ndarray:
        # Variance scales with std^2
        return norm_var * (self.delta_std ** 2)


class LOROSplitter:
    """
    Leave-One-Run-Out (LORO) Cross-Validation Splitter.
    In bioprocess modeling, random train/test split creates massive temporal autocorrelation leakage.
    LORO ensures the World Model generalizes to unseen bioreactor runs.
    """
    def __init__(self, transitions_df: pd.DataFrame):
        self.df = transitions_df
        self.run_ids = sorted(transitions_df["run_id"].unique().tolist())

    def split(self) -> Generator[Tuple[pd.DataFrame, pd.DataFrame, str], None, None]:
        for held_out_run in self.run_ids:
            train_mask = self.df["run_id"] != held_out_run
            val_mask = self.df["run_id"] == held_out_run

            train_df = self.df[train_mask].copy().reset_index(drop=True)
            val_df = self.df[val_mask].copy().reset_index(drop=True)

            yield train_df, val_df, held_out_run
