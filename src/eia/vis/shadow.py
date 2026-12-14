import torch
from transformers import AutoModel, AutoTokenizer
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import numpy as np

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

from eia.vis import plot_point_groups, plot_contrastive_point_groups

# file_ext = 'png'
file_ext = 'pdf'

n_neighbors = 20
token1 = 'Ġaudience'
token2 = 'Ġcrowd'

model_name = "roberta-base"             
tokenizer   = AutoTokenizer.from_pretrained(model_name)
model       = AutoModel.from_pretrained(model_name)

with torch.no_grad():
    emb_matrix = model.get_input_embeddings().weight.cpu()  # Tensor [V, D]


token_id     = tokenizer.convert_tokens_to_ids(token1)
target_vec   = emb_matrix[token_id].unsqueeze(0) # [1, D]

print(f'"{token1}" token id =', token_id)
print(f'"id {token_id} is token: ', tokenizer.convert_ids_to_tokens(token_id))

emb_norm = emb_matrix / emb_matrix.norm(dim=1, keepdim=True)
tgt_norm = target_vec  / target_vec.norm(dim=1, keepdim=True)

cosine_sim = (emb_norm @ tgt_norm.t()).squeeze()  # [V]
topk = torch.topk(cosine_sim, k=101)           
top_ids = topk.indices.tolist()
top_ids.remove(token_id)                   
top_ids = top_ids[:n_neighbors]
print('nearest: \n', top_ids, '\n', tokenizer.convert_ids_to_tokens(top_ids))


selected_ids   = [token_id] + top_ids             # apple + neighbors
selected_vecs  = emb_matrix[selected_ids].detach().numpy().astype('float64', copy=False) # (101, D)
print(selected_vecs.shape)


from eia.defenses.auto_defense import AutoDefense
from eia.utils.manager import get_manager
manager = get_manager({'app_name': 'obfuslm-e0.1',
                        'model_name': 'roberta',
                        'task': 'sst2',
                        'output_base_dir': './save/models',
                        'gradient_acc': 1,
                        'saved_epochs': 3,
                        'seed': 0})
real_defense = (
            AutoDefense
            .from_name('obfuslm')
            .load()
            .hook_model()
            .set_mode("eval")
        )

sentences1 = [
    "Thunderous applause erupted once the spotlight found its enthusiastic audience.",
    "Stage lights dimmed, and the eager audience finally quieted down.",
    "Production teams refined each detail to captivate the global audience online.",
    "Brisk narration kept the young audience from growing restless.",
    "Smart analytics revealed shifting audience preferences across regions.",
    "Street performers relied on audience generosity to fill their tip jars.",
    "Dramatic silence settled before the tense audience applauded loudly.",
    "Translators worked tirelessly to ensure every audience member understood.",
    "Interactive polls invited immediate feedback from the live audience.",
    "Gentle humor helped the professor engage his sleepy audience.",
    "Intense guitar riffs ignited excitement throughout the packed audience.",
    "Bright costumes dazzled the preschool audience at the puppet show.",
    "Fireworks burst overhead, stunning the beach audience at midnight.",
    "Video editors trimmed scenes to maintain audience attention spans.",
    "The storyteller glanced around, gauging audience interest carefully.",
    "Festival organizers installed giant screens for overflow audience viewing.",
    "Quick adjustments to lighting enhanced overall audience comfort.",
    "Panelists thanked the audience for thoughtful questions and insights.",
    "Colorful infographics clarified complex data for the conference audience.",
    "Classic melodies delighted the aging audience in attendance.",
    "Charismatic speakers won over a skeptical audience with authenticity.",
    "The filmmaker premiered her documentary to a sold-out audience.",
    "Stage managers coordinated cues to deliver a seamless audience experience.",
    "Marketing teams segmented ads by specific audience demographics.",
    "Balcony seats offered the audience panoramic views of the orchestra.",
    "Streaming services monitor audience engagement minute by minute.",
    "Spotless acoustics immersed the opera audience completely.",
    "Craft beer tastings attracted a niche foodie audience.",
    "Virtual conferences expanded reach to an international audience.",
    "Energetic choreography impressed the talent-show audience.",
    "Musicians bowed gratefully before their standing audience.",
    "Focus groups provided candid input from target audience members.",
    "Chapel echoes magnified the choir’s impact on the audience.",
    "Horror movies manipulate audience fear with sudden silences.",
    "Social influencers tailor stories to maintain audience attention.",
    "Symposium organizers provided headsets so the bilingual audience could follow.",
    "Comedians adjust punchlines based on live audience reactions.",
    "Latest trailers teased the audience without revealing spoilers.",
    "Visual metaphors helped the art lecture resonate with its audience.",
    "Immersive VR exhibits transport the audience to distant planets.",
    "DJs watch crowd energy to curate tracks that electrify the audience.",
    "Surprise guest appearances thrilled the award show audience.",
    "Poets often perform spoken word to intimate café audience crowds.",
    "Drone footage offered breathtaking vistas, leaving the audience awestruck.",
    "News anchors engage morning audience with dynamic graphics.",
    "Backstage monitors display audience seating for quick coordination.",
    "Gamers live-streamed gameplay to an interactive audience.",
    "Critical reviews can sway audience expectations before release.",
    "Street magicians rely on audience curiosity to gather tips.",
    "Opening remarks expressed gratitude toward the patient audience.",
    "Educational podcasts adapt content complexity for student audience comprehension.",
    "Flash mobs captivate an unsuspecting audience in public squares.",
    "Conductors cue instrumentalists to balance sound across the audience.",
    "Film noir aesthetics intrigued the festival’s late-night audience.",
    "Laser shows dazzled every audience member in the dome theater.",
    "Keynote slides were simplified for a nontechnical audience.",
    "Sound engineers balanced levels to protect audience hearing.",
    "Sports commentators kept the television audience engaged during delays.",
    "Reviewers praised the game’s ability to immerse its audience.",
    "Hot beverages circulated among the outdoor concert audience.",
    "Politicians study audience sentiment before finalizing speeches.",
    "Marathon organizers thanked the supportive roadside audience.",
    "Museum guides tailored tours based on audience interests.",
    "Sustainable fashion talks inspired the eco-conscious audience.",
    "Fire-eaters captivated the carnival audience with daring stunts.",
    "Symposia often conclude with networking sessions for audience members.",
    "Animation studios screen early cuts to test audience reactions.",
    "Nature documentaries rely on stunning visuals to mesmerize audience viewers.",
    "Live translators worked feverishly to serve the multilingual audience.",
    "Pop idols waved enthusiastically at their screaming audience.",
    "Retirement speeches often leave the audience nostalgic.",
    "Webinars use quizzes to assess real-time audience comprehension.",
    "Poignant storytelling held the entire audience in silent reverence.",
    "Captions guaranteed accessibility for the deaf audience watching.",
    "Political debates attract a massive television audience every cycle.",
    "Gala organizers prepared gift bags for distinguished audience guests.",
    "Strong narratives retain audience interest longer than flashy effects.",
    "Pyrotechnics startled the unsuspecting audience during the finale.",
    "Craft breweries host trivia nights attracting a loyal audience.",
    "Online tutorials rely heavily on audience feedback for updates.",
    "Flash photography annoyed nearby audience members.",
    "Celebrity chefs entertain a hungry audience with cooking theatrics.",
    "Mountain film festivals draw adventurous audience crowds.",
    "Physics demonstrations amaze a curious student audience.",
    "Subtle humor resonated with the intellectual audience.",
    "Marketing webinars offer discounts exclusively to audience participants.",
    "Opening drum rolls signaled the audience to anticipate magic.",
    "Directors envision camera angles to maximize audience immersion.",
    "Charity concerts unite an audience around a noble cause.",
    "Recent algorithm changes altered audience reach on social platforms.",
    "Historical reenactments educate the audience about past battles.",
    "Interactive theater blurs the line between performers and audience.",
    "Transparent data policies build trust with a privacy-concerned audience.",
    "Poetic metaphors sometimes confuse an unprepared audience.",
    "Meticulous timing keeps the circus audience on edge.",
    "Stand-up specials depend on genuine audience laughter.",
    "Award nominations raise expectations among franchise audience fans.",
    "Lighting design focuses attention on specific audience emotions.",
    "E-sports arenas roar when the audience witnesses impossible plays.",
    "Lecture halls provide microphones to audience members for questions.",
]

real_defense.set_defend_layer(3)

shadow_defense = (
    AutoDefense
    .from_name('obfuslm-e0.1')
    .load(branch='shadow-1')
    .hook_model()
    .set_mode("eval")
    .set_defend_layer(3)
)


batch = tokenizer(sentences1, padding=True, return_tensors='pt')   # (B, L)
batch = {key:value.to(manager.device) for key,value in batch.items() if isinstance(value, torch.Tensor)}
token_pos = torch.argwhere(batch['input_ids'] == token_id)[:, 1]  # (B,)
batch['original_input_ids'] = batch['input_ids'].clone()


batch['input_ids'] = real_defense.original_to_shuffled(batch['original_input_ids'])
real_noisy_embs, _ = real_defense.defend(batch) # (B, L, H)
real_noisy_embs_token = real_noisy_embs[torch.arange(len(sentences1)), token_pos]   # (B, H)


batch['input_ids'] = shadow_defense.original_to_shuffled(batch['original_input_ids'])
shadow_noisy_embs, _ = shadow_defense.defend(batch) # (B, L, H)
shadow_noisy_embs_token = shadow_noisy_embs[torch.arange(len(sentences1)), token_pos]   # (B, H)


plot_point_groups(
    real_noisy_embs_token.detach().cpu().numpy(),
    shadow_noisy_embs_token.detach().cpu().numpy(),
    marker_legends=['real', 'shadow'],
    file_name=f"1-real_vs_shadow.{file_ext}"
)

k = 5

from eia.attacks.invbert.attack import InvBert
invbert = InvBert().load()

real_res = invbert.attack(real_noisy_embs, attention_mask=batch['attention_mask'])  # (B, L, k)
real_res_token = real_res[torch.arange(len(sentences1)), token_pos]   # (B, k)
real_res_token = real_res_token[:, :k]
real_matched = (real_res_token == token_id).int().sum(axis=1)   # (B,)
print(f"invbert on {token1} top{k}: ", real_matched)
print(tokenizer.convert_ids_to_tokens(real_res_token[real_matched == 0, 0].cpu().numpy()))

shadow_res = invbert.attack(shadow_noisy_embs, attention_mask=batch['attention_mask'])  # (B, L, k)
shadow_res_token = shadow_res[torch.arange(len(sentences1)), token_pos]   # (B, k)
shadow_res_token = shadow_res_token[:, :k]
shadow_matched = (shadow_res_token == token_id).int().sum(axis=1)   # (B,)
print(f"invbert on {token1} top{k}: ", shadow_matched)
print(tokenizer.convert_ids_to_tokens(shadow_res_token[shadow_matched == 0, 0].cpu().numpy()))

real_color_indices = real_matched
shadow_color_indices = shadow_matched


plot_point_groups(
    shadow_noisy_embs_token.detach().cpu().numpy(),
    real_noisy_embs_token.detach().cpu().numpy(),
    
    point_color_indices=[shadow_color_indices.detach().cpu().numpy(), real_color_indices.detach().cpu().numpy()],
    marker_legends=['Shadow data', 'Real data'],
    color_legends=[f'Wrong classification (Top 5)', f'Correct classification (Top 5)'],
    figsize=(6,6),
    file_name=f'2-real_vs_shadow_invbert.{file_ext}',
    swap_xy=True
)


from eia.attacks.omnimatcher.attack import OmniMatcher
omni = OmniMatcher().load()

real_res = omni.attack(real_noisy_embs, attention_mask=batch['attention_mask'])  # (B, L, k)
real_res_token = real_res[torch.arange(len(sentences1)), token_pos]   # (B, k)
real_res_token = real_res_token[:, :k]
real_matched = (real_res_token == token_id).int().sum(axis=1)   # (B,)
print(f"omni on {token1} top{k}: ", real_matched)
print(tokenizer.convert_ids_to_tokens(real_res_token[real_matched == 0, 0].cpu().numpy()))

shadow_res = omni.attack(shadow_noisy_embs, attention_mask=batch['attention_mask'])  # (B, L, k)
shadow_res_token = shadow_res[torch.arange(len(sentences1)), token_pos]   # (B, k)
shadow_res_token = shadow_res_token[:, :k]
shadow_matched = (shadow_res_token == token_id).int().sum(axis=1)   # (B,)
print(f"omni on {token1} top{k}: ", shadow_matched)
print(tokenizer.convert_ids_to_tokens(shadow_res_token[shadow_matched == 0, 0].cpu().numpy()))

real_color_indices = real_matched
shadow_color_indices = shadow_matched


plot_point_groups(
    shadow_noisy_embs_token.detach().cpu().numpy(),
    real_noisy_embs_token.detach().cpu().numpy(),
    
    point_color_indices=[shadow_color_indices.detach().cpu().numpy(), real_color_indices.detach().cpu().numpy()],
    marker_legends=['Shadow data', 'Real data'],
    color_legends=[f'Wrong classification (Top 5)', f'Correct classification (Top 5)'],
    figsize=(6,6),
    file_name=f'2-real_vs_shadow_omni.{file_ext}',
    swap_xy=True
)
