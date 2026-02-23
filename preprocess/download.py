# from datasets import load_dataset

# cache_dir = "cache_dir"

# dataset = load_dataset("HuggingFaceH4/ultrachat_200k", cache_dir=cache_dir)

# print(dataset[0])
# print(len(dataset))

# from transformers import AutoModelForCausalLM, AutoTokenizer


# tokenizer = AutoTokenizer.from_pretrained("cache_dir/Llama-3.1-8B", trust_remote_code=True)

# model = AutoModelForCausalLM.from_pretrained("cache_dir/Llama-3.1-8B")

# print(model)

import datasets

cache_dir = "cache_dir"
dataset = datasets.load_dataset(
    "HuggingFaceH4/ultrafeedback_binarized",
    cache_dir=cache_dir,
)
