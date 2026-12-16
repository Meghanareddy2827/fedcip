import sys

import flwr as fl
import pandas as pd
from flwr.common import (Code, FitRes, GetParametersRes, Parameters, Status)

ADDRESS = "127.0.0.1:8081"


class CatBoostClient(fl.client.Client):
    def __init__(self, client_id):
        self.client_id = client_id
        self.data_path = f"datasets/processed/clients/client_{client_id}.csv"
        self.model_path = f"models/local_models/client_{client_id}_model.cbm"

    def get_parameters(self, ins):
        return GetParametersRes(
            status=Status(code=Code.OK, message="OK"),
            parameters=Parameters(tensors=[], tensor_type="cbm"),
        )

    def fit(self, ins):
        # Only the row count is read here. The data never leaves this program.
        rows = len(pd.read_csv(self.data_path, usecols=[0]))

        # The model was already trained on this data by train_local.py
        with open(self.model_path, "rb") as f:
            model_bytes = f.read()

        print(f"Client {self.client_id}: sending model "
              f"({len(model_bytes)} bytes), {rows} samples")

        return FitRes(
            status=Status(code=Code.OK, message="OK"),
            parameters=Parameters(tensors=[model_bytes], tensor_type="cbm"),
            num_examples=rows,
            metrics={"client_id": self.client_id},
        )


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("1", "2", "3"):
        sys.exit("Use: python federated/client/flower_client.py 1   (or 2, or 3)")
    fl.client.start_client(server_address=ADDRESS,
                           client=CatBoostClient(sys.argv[1]))
