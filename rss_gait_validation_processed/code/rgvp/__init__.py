"""Gait validation with the processed (flip-corrected) RSS mode files of Sample_Data/Inhouse_Gait_Dataset_Processed."""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
