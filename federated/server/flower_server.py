import json
import os

import flwr as fl
from catboost import CatBoostClassifier
from flwr.common import ndarrays_to_parameters
from flwr.server.strategy import FedAvg

ADDRESS = "127.0.0.1:8081"
OUTPUT_DIR = "models/federated"


class EnsembleStrategy(FedAvg):
    """Collects one CatBoost model per client and builds a weighted ensemble."""

    def aggregate_fit(self, server_round, results, failures):
        if failures or len(results) != 3:
            print(f"ERROR: need 3 clients, got {len(results)}. Nothing saved.")
            return None, {}

        os.makedirs(OUTPUT_DIR, exist_ok=True)
        total = sum(res.num_examples for _, res in results)
        members = []

        for _, res in sorted(results, key=lambda r: r[1].metrics["client_id"]):
            client_id = res.metrics["client_id"]
            model_bytes = res.parameters.tensors[0]

            model = CatBoostClassifier()
            model.load_model(blob=model_bytes)  # checks the model is valid

            file_name = f"client_{client_id}_model.cbm"
            with open(os.path.join(OUTPUT_DIR, file_name), "wb") as f:
                f.write(model_bytes)

            weight = res.num_examples / total
            members.append({"model": file_name,
                            "samples": res.num_examples,
                            "weight": weight})
            print(f"Received client {client_id}: "
                  f"{res.num_examples} samples, weight {weight:.6f}")

        with open(os.path.join(OUTPUT_DIR, "ensemble.json"), "w") as f:
            json.dump({"method": "weighted soft voting",
                       "members": members}, f, indent=2)

        print(f"Global ensemble saved in {OUTPUT_DIR}/")
        # The models stay separate. Nothing is averaged.
        return ndarrays_to_parameters([]), {}


def main():
    strategy = EnsembleStrategy(
        fraction_fit=1.0,
        fraction_evaluate=0.0,
        min_fit_clients=3,
        min_available_clients=3,
        initial_parameters=ndarrays_to_parameters([]),
    )
    print(f"Server waiting for 3 clients at {ADDRESS}")
    fl.server.start_server(
        server_address=ADDRESS,
        config=fl.server.ServerConfig(num_rounds=1),
        strategy=strategy,
    )


if __name__ == "__main__":
    main()
