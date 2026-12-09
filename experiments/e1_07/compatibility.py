"""Check the ordered selection rows emitted by each original evaluator."""
import json
from pathlib import Path
import sys

from experiments.e1_06.evaluate import partition_rows


def verify(output):
    for scored in sorted(output.iterdir()):
        evaluation = json.loads((scored/"evaluation.json").read_text())
        run = Path(evaluation["checkpoint"]).parent
        selection = json.loads((run/"selection.json").read_text())
        table = f"objects_{selection['bandwidth']}.csv"
        rows = partition_rows(scored/table)
        expected = (run/"manifests/validation_subset.txt").read_text().splitlines()
        if ([oid for oid,_ in rows] != expected or rows != partition_rows(run/f"epoch_{selection['epoch']}"/table)
                or abs(evaluation["miou"] - selection["miou"]) > 1e-8):
            raise ValueError(f"{run}: selection replay differs")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
