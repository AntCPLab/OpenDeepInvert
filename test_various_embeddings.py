from transformers import BertTokenizer, BertModel, RobertaModel
import torch, torch.nn.functional as F

tok  = BertTokenizer.from_pretrained("bert-base-uncased")
bert = BertModel.from_pretrained("bert-base-uncased")
print(bert.base_model)

def get_input_emb(sentence):
    ids = torch.tensor(tok.encode(sentence, add_special_tokens=True))[None]
    with torch.no_grad():
        return bert.embeddings(ids)[0]   # shape (len, 768)

a = get_input_emb("the cat sat .")
b = get_input_emb("cat is cute .")

vec_a = a[2]
vec_b = b[1]
cos   = F.cosine_similarity(vec_a, vec_b, dim=0)
print(f"cosine(sim) between the two 'cat' embeddings = {cos.item():.4f}")


print('word embeddings:\n', bert.embeddings.word_embeddings.weight.mean(dim=1)[:20])
print('posi embedding:\n', bert.embeddings.position_embeddings.weight.mean(dim=1)[:20])

roberta = RobertaModel.from_pretrained('roberta-base')
emb1 = roberta.get_input_embeddings().weight[1243]
emb2 = roberta.get_input_embeddings().weight[92]
print("emb1 l2 norm: ", torch.norm(emb1))
print("emb2 l2 norm: ", torch.norm(emb2))
torch.set_printoptions(
    threshold=10000,
    edgeitems=100,
)
print("all norms: ", torch.norm(roberta.get_input_embeddings().weight, dim=-1))
print("all norms mean: ", torch.norm(roberta.get_input_embeddings().weight, dim=-1).mean())