# python preprocess/combine_val.py \
#     --input_files /root/autodl-tmp/influence/dataset/ultrafeedback/val.jsonl /root/autodl-tmp/influence/dataset/oasst-10k/val.jsonl \
#     --output_file /root/autodl-tmp/influence/dataset/combined_val/val_ultra-oasst-10k.jsonl

python preprocess/combine_val.py \
    --input_files /root/autodl-tmp/influence/dataset/ultrafeedback/val.jsonl /root/autodl-tmp/influence/dataset/goldenhh-10k/val.jsonl \
    --output_file /root/autodl-tmp/influence/dataset/combined_val/val_ultra-goldenhh10k.jsonl

python preprocess/combine_val.py \
    --input_files /root/autodl-tmp/influence/dataset/ultrafeedback/val.jsonl /root/autodl-tmp/influence/dataset/oasst-10k/val.jsonl /root/autodl-tmp/influence/dataset/goldenhh-10k/val.jsonl \
    --output_file /root/autodl-tmp/influence/dataset/combined_val/val_ultra-oasst10k-goldenhh10k.jsonl

