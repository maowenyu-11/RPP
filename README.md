>📋  A  README.md for code accompanying our paper APPR

# Personalizing Prompts of LLMs in Recommendation with Reinforcement Learning


## 1. Prepare the environment

 Prepare the environment to evaluate on ChatGPT and LLaMa2-7b-chat
```
git clone https://github.com/maowenyu-11/APPR.git
cd APPR
pip install -r requirements.txt
```
 Prepare the environment to evaluate on Alpaca
```
pip install -r requirements_A.txt
```
## 2. Prepare the pre-trained LLMs

Insert the API of gpt-3.5-turbo to openai_api.yaml to test the performance of ChatGPT

Download the pre-trained LLaMa2-7B-chat model (<https://ai.meta.com/llama/>)

Download the pre-trained huggingface model of LLaMA2-7B to finetune Alpaca (<https://huggingface.co/meta-llama/Llama-2-7b-hf>)

## 2. Prepare the checkpoints of APPR and finetuned Alpaca
Put the checkpoints of APPR to the dir path saved/ and the checkpoints of finetuned Alpaca to the dir path checkpoints/

## Training

 We use the NVIDIA GeForce RTX 3090 (24GB GPU) to conduct all our experiments. To run the code on Motif, please use the following command:

```
python -u  main_mol.py \
 --dataset motif \
 --domain basis \
 --shift concept \
 --lr 1e-3 \
 --min_lr 1e-6 \
 --weight_decay 0.1 \
 --hidden 128 \
 --epoch 200 \
 --batch_size 128 \
 --trails 10 \
 --pretrain 40 \
 --constraint 0.7 \
 --layers 3 \
 --g 0.5 \
 --l 0.5 \

```
```
 python -u  main_mol.py \
 --dataset motif \
 --domain size \
 --shift covariate \
 --lr 1e-3 \
 --min_lr 1e-3 \
 --weight_decay 0 \
 --hidden 64 \
 --epoch 200 \
 --batch_size 1024 \
 --trails 10 \
 --pretrain 40 \
 --constraint 0.7 \
 --layers 3 \
 --g 1 \
 --l 0.2 >>
```
>📋  To run the code on HIV, please use the following command:
```
python -u  main_hiv_size.py \
 --dataset hiv \
 --domain size \
 --lr=0.001 \
 --min_lr 1e-6 \
 --weight_decay 0.01 \
 --hidden 300 \
 --epoch 100 \
 --batch_size 256 \
 --trails 10 \
 --pretrain 80 \
 --constraint 0.7 \
 --g 0.5 \
 --l 0.5
```
```
python -u  main_hiv_scaffold.py \
 --dataset hiv \
 --domain scaffold \
 --shift concept \
 --lr 1e-2 \
 --min_lr 1e-6 \
 --weight_decay 1e-5 \
 --hidden 128 \
 --epoch 200 \
 --batch_size 1024 \
 --trails 10 \
 --pretrain 40 \
 --layers 3 \
 --pred 1 \
 --g 1 \
 --l 0.1
```
>📋  To run the code on Molbbbp, please use the following command:
```
python -u  main_bbbp.py \
 --dataset molbbbp \
 --domain size \
 --lr 1e-2 \
 --min_lr 1e-6 \
 --weight_decay 1e-5 \
 --hidden 128 \
 --epoch 100 \
 --batch_size 64 \
 --trails 10 \
 --pretrain 20 \
 --constraint 0.2 \
 --layers 2 \
 --g 0.5 \
 --l 0.2
```
```
python -u main_bbbp.py \
--dataset ogbg-molbbbp \
--domain scafold \
--batch_size 1024 \
--lr 0.0001 \
--hidden 300 \
--weight_decay 0 \
--trails 10 \
--pretrain 80 \
--constraint 0.7 \
--epochs 100 \
--g 0.2 \
--l 0.2 

```
>📋  To run the code on CMNIST, please use the following command:
```
python -u  main_mol.py \
 --dataset cmnist \
 --domain color \
 --shift covariate \
 --lr 1e-3 \
 --min_lr 1e-3 \
 --weight_decay 0 \
 --hidden 32 \
 --epoch 150 \
 --batch_size 256 \
 --trails 10 \
 --pretrain 60 \
 --layers 5 \
 --constraint 0.7 \
 --g 0.5 \
 --l 0.1 

```

 
