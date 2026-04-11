import torch
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("path", help="Path to training_args.bin")
parsed_args = parser.parse_args()

args = torch.load(parsed_args.path, map_location="cpu")

print(type(args))
print(args)