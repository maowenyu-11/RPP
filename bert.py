from transformers import BertTokenizer, BertModel
import torch
from transformers import BertModel, BertTokenizer, BertConfig
from sklearn.decomposition import PCA
import numpy as np


def sentoemb(sentences):

    tokenizer = BertTokenizer.from_pretrained('model/bert')
    model = BertModel.from_pretrained('model/bert', )
    embeddings = torch.ones(200, 768)
    for i in range(200):
        text_dict = tokenizer.encode_plus(sentences[i],
                                          add_special_tokens=True,
                                          return_attention_mask=True)
        input_ids = torch.tensor(text_dict['input_ids']).unsqueeze(0)
        token_type_ids = torch.tensor(text_dict['token_type_ids']).unsqueeze(0)
        attention_mask = torch.tensor(text_dict['attention_mask']).unsqueeze(0)

        res = model(input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids)

        pooler_output = res.pooler_output.detach()

        # 假设你的768维嵌入向量存储在embeddings变量中，形状为(n_samples, 768)
        embedding = pooler_output  # 替换为你的实际嵌入向量
        embeddings[i] = embedding

    # 创建PCA对象，指定目标维度为64
    pca = PCA(n_components=64)

    # 对嵌入向量进行降维
    lowDmat = pca.fit_transform(embeddings)
    lowDmat = torch.tensor(lowDmat)
    return lowDmat


# reduced_embeddings是降维后的64维向量，形状为(n_samples, 64)

if __name__ == '__main__':
    sentence = ["nihao", "shiwo"]

    sentoemb(sentence)