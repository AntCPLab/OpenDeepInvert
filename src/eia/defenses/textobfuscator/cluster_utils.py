from sklearn.cluster import KMeans
import torch
import time
from tqdm import tqdm

from ...utils.cte import CteExtractor
        

def run_cluster(model, dataloader, target_layer=3, cluster_num=100):
    """
    For sentence-level task.
    """
    cte_extractor = CteExtractor(model)
    token_embeddings, valid_token_ids = cte_extractor.generate_average_token_embeddings(dataloader, target_layer)
    # token_embeddings, sample2vocab = generate_token_embeddings(model, dataloader, accelerator, target_layer)
    
    print(f'Clustering...', flush=True)
    start_time = time.time()
    clusters = KMeans(n_clusters=cluster_num, random_state=0).fit(token_embeddings)
    cluster_results = clusters.predict(token_embeddings)
    cluster_center = torch.tensor(clusters.cluster_centers_, dtype=token_embeddings.dtype).to(model.device)
    print(f'Clustering...done! cost {time.time()-start_time}')

    token2cluster = {}
    for sample_id, cluster_id in enumerate(cluster_results):
        token2cluster[valid_token_ids[sample_id]] = int(cluster_id.item())
    return token2cluster, cluster_center, token_embeddings, valid_token_ids

def redivide_cluster(label_related_words, cluster_center, tokenizer, token2cluster, token_embeddings, embeddings_to_vocabulary, cluster_num):
    """
    For sentence-level task.
    """
    label_related_words_ids = [tokenizer.convert_tokens_to_ids(item) for item in label_related_words]
    LRWords_cluster = [[token2cluster[token_id] for token_id in label_i] for label_i in label_related_words_ids]
    LRWords_cluster = torch.tensor(LRWords_cluster)
    
    label_num, topk = LRWords_cluster.shape
    token_id_to_emb_idx = {value:key for key,value in enumerate(embeddings_to_vocabulary)}
    
    for i in range(label_num):
        label_i_topk = LRWords_cluster[i]
        label_i_clusters = set(label_i_topk.tolist())
        for j in range(i+1, label_num):
            label_j_topk = LRWords_cluster[j]
            conflit_mask = (label_i_topk.unsqueeze(1) == label_j_topk.unsqueeze(0))
            conflit_pairs = conflit_mask.nonzero()

            for conflit_item in conflit_pairs:
                token_id = label_related_words_ids[j][conflit_item[1]]
                token_embedding = token_embeddings[token_id_to_emb_idx[token_id]]
                candicate_cluster = torch.topk(torch.cdist(token_embedding.unsqueeze(0).type_as(cluster_center), cluster_center), k=min(30, cluster_num))[1].squeeze()
                for candicate in candicate_cluster:
                    candicate = candicate.item()
                    if candicate not in label_i_clusters:
                        token2cluster[token_id] = candicate
                        break
    ori_cluster_center = cluster_center.cpu().detach().clone()
    cluster_center =  [[] for i in range(cluster_num)]
    for token_id, cluster_id in token2cluster.items():
        if token_id == 1:
            continue
        cluster_center[cluster_id].append(token_embeddings[token_id_to_emb_idx[token_id]])
    for cluster_id in range(cluster_num):
        cluster_center[cluster_id] = torch.stack(cluster_center[cluster_id]).mean(dim=0)
    cluster_center = torch.stack(cluster_center)
    # print(torch.nn.functional.cosine_similarity(ori_cluster_center, cluster_center))
    # Assign a non-existent cluster to all tokens that do not appear in the dataset
    for i in range(tokenizer.vocab_size):
        if i not in token2cluster:
            token2cluster[i] = cluster_num
    return token2cluster, cluster_center



def generate_token_prototype(model, dataloader, target_layer):
    """
    For token-level task.
    """
    model.eval()
    pro_bar = tqdm(range(len(dataloader)))

    cte_extractor = CteExtractor(model)
    dataloader = cte_extractor.transform(dataloader, target_layer)
    
    hidden_size = model.config.hidden_size
    device = model.device
    pro_bar.set_description('Generating token prototypes')
    candicate_prototype = torch.zeros(model.config.num_labels, hidden_size, device=device)
    token_cnt = torch.zeros(model.config.num_labels, device=device)
    for batch in dataloader:
        with torch.no_grad():
            batch = {key:value.to(device) for key,value in batch.items()}
            
            label_ids = batch['labels']
            target_hidden_states = batch["hidden_states"]
            attention_mask = batch['attention_mask']
            
            valid_ids = (attention_mask!=0) & (label_ids!=-100)
        
            label_ids = label_ids[valid_ids]
            target_hidden_states = target_hidden_states[valid_ids]

            candicate_prototype.scatter_add_(0, label_ids.unsqueeze(1).repeat(1, 768), target_hidden_states)
            token_cnt.scatter_add_(0, label_ids, torch.ones(label_ids.shape).type_as(token_cnt))

        pro_bar.update(1)
    candicate_prototype = (candicate_prototype/token_cnt.unsqueeze(1)).cpu()
    return candicate_prototype