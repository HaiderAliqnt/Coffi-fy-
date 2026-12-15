import sys
import subprocess
from prefect import flow, task

python_bin = sys.executable


@task(retries=1, retry_delay_seconds=2)
def run_step(name, path):
    print("running step:", name)
    result = subprocess.run([python_bin, path], check=True)
    return result.returncode


@flow(name="coffify-training")
def training_flow():
    run_step("preprocess", "src/preprocess.py")
    run_step("train_classifier", "src/train_classifier.py")
    run_step("train_regressor", "src/train_regressor.py")
    run_step("train_clusterer", "src/train_clusterer.py")
    run_step("evaluate", "src/evaluate.py")
    print("training flow complete")


if __name__ == "__main__":
    training_flow()
