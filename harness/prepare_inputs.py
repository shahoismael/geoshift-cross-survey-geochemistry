"""Build the input tables of the harness (data/interim/) from public sources.

NGSA and NASGL are read from the GeoShift data archive
(https://doi.org/10.5281/zenodo.25833885). GEMAS is not in that archive. It is
downloaded from its publisher, Geological Survey Ireland (CC BY 4.0), and put into
the row order of the fold files.

GEMAS carries no censoring flags: values below the limit were replaced by a constant.
A constant is read as half the detection limit when it
  - is the lowest value of the element,
  - fills at least 1% of the rows, and
  - occurs at least ten times as often as the next most frequent value.
The limit is then twice the constant.

    python harness/prepare_inputs.py --archive GeoShift-data-v1.1.0.zip
    python harness/prepare_inputs.py --archive GeoShift-data-v1.1.0.zip --gemas-zip FILE

--archive accepts the zip file or the extracted folder. --gemas-zip uses a copy of the
GEMAS file that is already on disk instead of downloading it.
"""
import argparse
import io
import os
import struct
import sys
import urllib.request
import zipfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geoshift.config import INTERIM, PREREG                                # noqa: E402

GEMAS_URL = ("https://gsi.geodata.gov.ie/downloads/Geochemistry/Data/"
             "IE_GSI_GEMAS_Geochemistry_Agricultural_Grazing_Land_Soil_EU_WGS84.zip")
GEMAS_PAGE = "https://data.gov.ie/dataset/gsi-gemas-european-geochemical-data"
GEMAS_TABLE = "IE_GSI_GEMAS_Agricultural_Soil_Ap_Samples_AR_XRF_EU_WGS84.dbf"
GEMAS_CSV = os.path.join(INTERIM, "..", "GEMAS", "GEMAS_Ap_AquaRegia_XRF.csv")
MIN_SHARE, MIN_DOMINANCE = 0.01, 10
ELEMENTS = ("Ag Al As Au B Ba Be Bi Ca Cd Ce Co Cr Cs Cu Fe Ga Ge Hf Hg In K La Li Mg "
            "Mn Mo Na Nb Ni P Pb Pd Pt Rb Re S Sb Sc Se Sn Sr Ta Te Th Ti Tl U V W Y Zn "
            "Zr").split()
META = ["survey", "sample_id", "latitude", "longitude"]


def write(survey, meta, conc, mask, lod):
    os.makedirs(INTERIM, exist_ok=True)
    for kind, frame in (("meta", meta), ("conc", conc), ("mask", mask), ("lod", lod)):
        frame.reset_index(drop=True).to_parquet(
            os.path.join(INTERIM, f"{survey}_{kind}.parquet"), index=False)
    print(f"{survey.upper():6s} {len(meta):,} rows, {conc.shape[1]} elements, "
          f"{int(mask.to_numpy().sum()):,} censored cells")


def archive_reader(path):
    """Return a function that reads one table of the archive, zipped or extracted."""
    if os.path.isdir(path):
        return lambda name: pd.read_csv(os.path.join(path, "observational", name))
    archive = zipfile.ZipFile(path)

    def read(name):
        member = next(n for n in archive.namelist() if n.endswith("observational/" + name))
        return pd.read_csv(io.BytesIO(archive.read(member)))
    return read


def prepare_archived_surveys(path):
    read = archive_reader(path)
    samples = read("samples.csv").set_index("row_id")
    tables = [read(f).set_index("row_id") for f in (
        "concentrations_mg_per_kg.csv", "left_censored_flags.csv",
        "detection_limits_mg_per_kg.csv")]
    for survey in ("NGSA", "NASGL"):
        rows = samples.index[samples["survey"] == survey]
        conc, mask, lod = (t.loc[rows, [c for c in t.columns if c in ELEMENTS]]
                           for t in tables)
        write(survey.lower(), samples.loc[rows, META], conc, mask.astype("int8"), lod)


def read_dbf(raw):
    """Read a dBase table as text columns."""
    n_rows, header, width = struct.unpack("<IHH", raw[4:12])
    fields, pos = [], 32
    while raw[pos] != 0x0D:
        fields.append((raw[pos:pos + 11].split(b"\0")[0].decode("ascii"), raw[pos + 16]))
        pos += 32
    rows = []
    for i in range(n_rows):
        at, row = header + i * width + 1, []
        for _, size in fields:
            row.append(raw[at:at + size].decode("utf-8", "replace").strip())
            at += size
        rows.append(row)
    return pd.DataFrame(rows, columns=[name.upper() for name, _ in fields])


def half_limit(values):
    """The constant that stands for values below the limit, or None."""
    counts = values.dropna().value_counts()
    if len(counts) < 2:
        return None
    constant, repeats = float(counts.index[0]), int(counts.iloc[0])
    is_substitute = (constant > 0 and constant == float(values.min())
                     and repeats >= MIN_SHARE * len(values)
                     and repeats >= MIN_DOMINANCE * int(counts.iloc[1]))
    return constant if is_substitute else None


def prepare_gemas(zip_path):
    if zip_path:
        raw = open(zip_path, "rb").read()
    else:
        print("downloading GEMAS from Geological Survey Ireland ...")
        try:
            with urllib.request.urlopen(GEMAS_URL, timeout=300) as response:
                raw = response.read()
        except OSError as error:
            sys.exit(f"GEMAS download failed ({error}).\nDownload the SHP file by hand from "
                     f"{GEMAS_PAGE}\nand rerun with --gemas-zip FILE.")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        member = next(n for n in z.namelist() if n.endswith(GEMAS_TABLE))
        table = read_dbf(z.read(member))

    table.index = pd.to_numeric(table["ID"], errors="coerce")
    table = table[table.index.notna() & (table.index != 0)]
    if table.index.duplicated().any():
        raise ValueError("duplicate sample identifiers in the GEMAS table")

    # The fold files hold 2,113 GEMAS rows; the last five are blank rows of the source.
    order = pd.read_csv(os.path.join(PREREG, "folds-loso.csv"))
    order = order.loc[order["survey"] == "GEMAS", "sample_id"]
    ids = pd.to_numeric(order, errors="coerce")
    absent = sorted(set(ids.dropna()) - set(table.index))
    if absent:
        raise ValueError(f"{len(absent)} GEMAS samples of the fold files are missing "
                         f"from the download, first {absent[0]}")
    table = table.reindex(ids).reset_index(drop=True)

    os.makedirs(os.path.dirname(GEMAS_CSV), exist_ok=True)
    table.to_csv(GEMAS_CSV, index=False)

    column = {e: e.upper() + "_" if e.upper() + "_" in table.columns else e.upper()
              for e in ELEMENTS}
    conc = pd.DataFrame({e: pd.to_numeric(table[c], errors="coerce")
                         for e, c in column.items()})
    mask = pd.DataFrame(0, index=conc.index, columns=ELEMENTS, dtype="int8")
    lod = pd.DataFrame(np.nan, index=conc.index, columns=ELEMENTS)
    for e in ELEMENTS:
        constant = half_limit(conc[e])
        if constant is not None:
            below = conc[e] == constant
            mask[e] = below.astype("int8")
            lod.loc[below, e] = 2 * constant
            conc.loc[below, e] = np.nan
    meta = pd.DataFrame({"survey": "GEMAS", "sample_id": order.astype(str).to_numpy(),
                         "latitude": pd.to_numeric(table["YCOO"], errors="coerce"),
                         "longitude": pd.to_numeric(table["XCOO"], errors="coerce")})
    meta.loc[ids.isna().to_numpy(), "sample_id"] = None
    write("gemas", meta, conc, mask, lod)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--archive", required=True,
                        help="GeoShift data archive, zip file or extracted folder")
    parser.add_argument("--gemas-zip", help="GEMAS zip file already on disk")
    args = parser.parse_args()
    prepare_archived_surveys(args.archive)
    prepare_gemas(args.gemas_zip)
    print(f"written to {INTERIM}")


if __name__ == "__main__":
    main()
