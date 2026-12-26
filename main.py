import argparse

from src.predict import predict
from src.train import train


def main():
    parser = argparse.ArgumentParser(description="Bitcoin Prediction")
    parser.add_argument("step", nargs="?", default="all", choices=["train", "predict", "all"])
    step = parser.parse_args().step
    if step in ("train", "all"):
        train()
    if step in ("predict", "all"):
        predict()


if __name__ == "__main__":
    main()
