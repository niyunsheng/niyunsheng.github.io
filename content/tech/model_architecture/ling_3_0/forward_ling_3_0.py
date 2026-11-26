import transformers
import torch

# python -m pip install transformers==4.56.2

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--model_id", type=str, default="./flash_proxy")
args = parser.parse_args()

config = transformers.AutoConfig.from_pretrained(args.model_id, trust_remote_code=True)
print(config)
with torch.device("meta"):
    model = transformers.AutoModel.from_config(config, trust_remote_code=True)
    print(model)
    print(sum(p.numel() for p in model.parameters())/1e9, "B")

model.to_empty(device=torch.device("cuda"))

input_ids = torch.randint(0, config.vocab_size, (1, 1024), device=torch.device("cuda"), dtype=torch.int32)
print(input_ids.shape)
kwargs = {}
if "flash" in args.model_id:
    kwargs["run_mtp"] = True
output = model(input_ids, **kwargs)

print(output.logits.shape)