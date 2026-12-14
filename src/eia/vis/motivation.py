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

n_neighbors = 10
# token1 = 'Ġshirt'
# token2 = 'Ġsweater'
# token1 = 'Ġmovies'
# token2 = 'Ġfilmmakers'
# token1 = 'Ġtheir'
# token2 = 'Ġyour'
# token1 = 'Ġmusic'
# token2 = 'Ġsongs'
# token2 = 'Ġjazz'
# token1 = 'Ġheart'
# token2 = 'Ġsouls'
# token1 = 'Ġlife'
# token2 = 'Ġexistence'
token1 = 'Ġaudience'
token2 = 'Ġcrowd'


# model_name = "bert-base-uncased"                 
model_name = "roberta-base"
tokenizer   = AutoTokenizer.from_pretrained(model_name)
model       = AutoModel.from_pretrained(model_name)

with torch.no_grad():
    emb_matrix = model.get_input_embeddings().weight.cpu()  # [V, D]

token_id     = tokenizer.convert_tokens_to_ids(token1)
target_vec   = emb_matrix[token_id].unsqueeze(0) # [1, D]

print(f'"{token1}" token id =', token_id)
print(f'"id {token_id} is token: ', tokenizer.convert_ids_to_tokens(token_id))

emb_norm = emb_matrix / emb_matrix.norm(dim=1, keepdim=True)
tgt_norm = target_vec  / target_vec.norm(dim=1, keepdim=True)

cosine_sim = (emb_norm @ tgt_norm.t()).squeeze()  # [V]
# Take out the nearest neighbors
topk = torch.topk(cosine_sim, k=101)
top_ids = topk.indices.tolist()
top_ids.remove(token_id)
top_ids = top_ids[:n_neighbors]
print('nearest: \n', top_ids, '\n', tokenizer.convert_ids_to_tokens(top_ids))

selected_ids   = [token_id] + top_ids
selected_vecs  = emb_matrix[selected_ids].detach().numpy().astype('float64', copy=False) # (n_neighbors + 1, D)
print(selected_vecs.shape)


from eia.defenses.auto_defense import AutoDefense
from eia.utils.manager import get_manager
manager = get_manager({'app_name': 'obfuslm-e0.1',
                        'model_name': 'roberta',
                        'task': 'sst2',
                        'output_base_dir': './save/models',
                        'saved_epochs': 3,
                        'gradient_acc': 1,
                        'seed': 0})
real_defense = (
            AutoDefense
            .from_name('obfuslm')
            .load()
            .hook_model()
            .set_mode("eval")
        )

# -1 is the word embedding layer
real_defense.set_defend_layer(-1)

batch = {}
batch['input_ids'] = real_defense.original_to_shuffled(torch.as_tensor(selected_ids).unsqueeze(1))
batch['attention_mask'] = torch.ones_like(batch['input_ids'])

hidden_states1 = real_defense.defend(batch)[0].squeeze(1).detach().cpu()
print(hidden_states1.shape)
# hidden_states1= hidden_states1 / hidden_states1.norm(dim=1, keepdim=True)
hidden_states1 = hidden_states1.numpy().astype('float64')


color_indices1 = [0] + [1] * n_neighbors
color_indices2 = [2] + [3] * n_neighbors
plot_point_groups(
    selected_vecs,
    hidden_states1,
    group_marker_indices=[3, 4],
    point_color_indices=[color_indices1, color_indices2],
    marker_legends=[f'Original Embeddings', 'Obfuscated Embeddings'],
    # color_legends=[f'"audience"', f'neighbors of "audience"', f'obfuscated "audience"', f'obfuscated neighbors of "audience"'],
    point_text=[tokenizer.convert_ids_to_tokens(i)[1:] for i in selected_ids] * 2,
    point_text_fontsize=12,
    legend_pos='upper left',
    legend_fontsize=14,
    figsize=(7,6),
    file_name=f'0-neighbors.{file_ext}',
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

sentences2 = [
    "Excited chatter spread through the crowd awaiting sunrise balloons.",
    "Bright confetti rained over the cheering crowd after victory.",
    "Security guards directed the crowd toward multiple exit doors.",
    "Phone screens glowed as the crowd recorded the performance.",
    "Thunderous drums pulsed, energizing the huge crowd downtown.",
    "Umbrellas blossomed when the crowd felt unexpected raindrops.",
    "Vendors weaved skillfully through the hungry crowd with snacks.",
    "A sudden hush silenced the crowd before the speech.",
    "Fireworks erupted, and the crowd gasped in wonder.",
    "Colorful flags waved above the jubilant crowd at carnival.",
    "Police formed barriers to guide the restless crowd safely.",
    "Street performers captivated the evening crowd with acrobatics.",
    "Loud chants rolled across the soccer crowd like thunder.",
    "Camera flashes lit up the crowd during red-carpet arrivals.",
    "Musicians fed off the energy of the dancing crowd.",
    "Food trucks struggled to serve the impatient crowd quickly.",
    "A lone protester addressed the skeptical crowd with passion.",
    "Drones hovered overhead, filming the vast crowd in HD.",
    "Sunset painted golden light across the festival crowd.",
    "Whistles pierced the air as the crowd erupted in applause.",
    "Generous donors mingled among the gala crowd sipping champagne.",
    "Neon bracelets flickered throughout the nighttime concert crowd.",
    "Panicked screams rippled when the crowd felt earthquake tremors.",
    "Streetlights illuminated the crowd dispersing after midnight fireworks.",
    "Stadium speakers blasted anthems, uniting the massive crowd.",
    "Hushed anticipation settled on the crowd before unveiling.",
    "Fire dancers mesmerized the beach crowd at dusk.",
    "Flash mobs delighted an unsuspecting crowd in the plaza.",
    "Volunteers handed water to the marathon crowd of runners.",
    "Drone footage revealed the true size of the rallying crowd.",
    "Scattered laughter spread through the comedy club crowd.",
    "Fog machines cloaked the concert crowd in mystic haze.",
    "Synchronized clapping echoed through the basketball crowd.",
    "Banners rose proudly above the patriotic crowd on parade day.",
    "Police sirens cut through the chanting protest crowd.",
    "Soft melodies quieted the restless crowd at bedtime concert.",
    "Sunshine warmed the picnic crowd gathered in the park.",
    "Merch booths attracted a curious crowd before the show.",
    "Mystery lights in the sky stunned the carnival crowd.",
    "A surprise guest star electrified the award-show crowd.",
    "Chilly winds couldn’t dampen the enthusiasm of the crowd.",
    "Stilt walkers towered above the fascinated crowd of children.",
    "Volcanic ash masked the terrified crowd’s escape route.",
    "Virtual reality headsets immersed the expo crowd in space travel.",
    "Organizers distributed glow sticks to the nighttime crowd.",
    "Traditional drums summoned a joyful crowd to dance.",
    "Fog lifted revealing a massive crowd on the hillside.",
    "Police horses calmly guided the outdoor concert crowd.",
    "A heartfelt speech brought the graduation crowd to tears.",
    "Electric guitars roared, and the crowd went wild.",
    "Rain-soaked fans refused to abandon the stadium crowd.",
    "Colorful smoke cannons surprised the festival crowd.",
    "News drones broadcast live images of the marching crowd.",
    "Street food aromas enticed the bustling market crowd.",
    "Bells rang loudly, turning heads in the church crowd.",
    "Large screens ensured every crowd member saw the action.",
    "Friendly volunteers directed the fairground crowd to exits.",
    "Samba rhythms swept the carnival crowd into motion.",
    "Helicopters hovered, monitoring the demonstration crowd below.",
    "Curious tourists joined the local crowd celebrating harvest festival.",
    "Puppeteers delighted the small crowd of preschoolers.",
    "Spotlights scanned across the euphoric crowd all night.",
    "A sudden power outage startled the indoor crowd.",
    "Jazz melodies soothed the intimate lounge crowd.",
    "Rescuers searched the avalanche site despite the anxious crowd.",
    "The aroma of spices drifted through the food-fair crowd.",
    "Massive waves thrilled the surfing competition crowd.",
    "Speakers blared instructions, calming the evacuation crowd.",
    "Color guards marched proudly before the parade crowd.",
    "Ministers addressed the congregation crowd with heartfelt sermons.",
    "Football chants thundered across the packed stadium crowd.",
    "Snowflakes fell gently on the holiday market crowd.",
    "Red lanterns illuminated the New Year crowd in Chinatown.",
    "Charity runners high-fived supporters lining the crowd barriers.",
    "Subway delays frustrated the morning commute crowd.",
    "Stage fog momentarily obscured the front-row crowd.",
    "Organ music captivated the cathedral crowd during service.",
    "Political slogans echoed loudly among the rally crowd.",
    "Blue balloons drifted above the memorial crowd silently.",
    "Magicians tossed cards into the amazed crowd.",
    "Synchronized swimmers waved to the poolside crowd.",
    "Flashbulbs popped relentlessly as celebrities greeted the crowd.",
    "Acrobatics drew cheers from the circus crowd.",
    "Lemonade stands quenched thirst among the scorching fairground crowd.",
    "Sirens wailed, urging the street-festival crowd to disperse.",
    "Art installations invited interaction from the gallery crowd.",
    "Hot air balloons lifted slowly, awing the sunrise crowd.",
    "Mountain vistas drew a contemplative crowd of hikers.",
    "Engine roars thrilled the motorsport crowd in grandstands.",
    "Holiday carolers serenaded the downtown shopping crowd.",
    "Robots handed flyers to the tech-conference crowd.",
    "Comic book releases drew a costumed crowd at midnight.",
    "Champagne toasts echoed through the banquet hall crowd.",
    "Guides used megaphones to address the museum queue crowd.",
    "Lanterns guided the festival crowd along riverbanks.",
    "Summer heat exhausted the outdoor theater crowd.",
    "Bhangra beats energized the multicultural wedding crowd.",
    "Fire trucks maneuvered carefully through the street-party crowd.",
    "Spotlight followed the dancer, hypnotizing the silent crowd.",
    "Drone shows replaced fireworks, fascinating the lakeside crowd.",
]

real_defense.set_defend_layer(3)


batch1 = tokenizer(sentences1, padding=True, return_tensors='pt')
batch1 = {key:value.to(manager.device) for key,value in batch1.items() if isinstance(value, torch.Tensor)}
token_pos1 = torch.argwhere(batch1['input_ids'] == token_id)[:, 1]


from transformers import AutoModelForMaskedLM
model = AutoModelForMaskedLM.from_pretrained(model_name).to(manager.device)
model.eval()

output = model(**batch1, output_hidden_states=True)
plain_token1_states = output.hidden_states[-1][torch.arange(len(sentences1)), token_pos1]



batch1['input_ids'] = real_defense.original_to_shuffled(batch1['input_ids'])
perturbed_token1_embs, _ = real_defense.defend(batch1)[:2]
output = model(inputs_embeds=perturbed_token1_embs, output_hidden_states=True)
perturbed_token1_states = output.hidden_states[-1][torch.arange(len(sentences1)), token_pos1]



token_id2     = tokenizer.convert_tokens_to_ids(token2)
batch2 = tokenizer(sentences2, padding=True, return_tensors='pt')
batch2 = {key:value.to(manager.device) for key,value in batch2.items() if isinstance(value, torch.Tensor)}
token_pos2 = torch.argwhere(batch2['input_ids'] == token_id2)[:, 1]


output = model(**batch2, output_hidden_states=True)
plain_token2_states = output.hidden_states[-1][torch.arange(len(sentences2)), token_pos2]



batch2['input_ids'] = real_defense.original_to_shuffled(batch2['input_ids'])
perturbed_token2_embs, _ = real_defense.defend(batch2)[:2]
output = model(inputs_embeds=perturbed_token2_embs, output_hidden_states=True)
perturbed_token2_states = output.hidden_states[-1][torch.arange(len(sentences2)), token_pos2]


plot_point_groups(
    plain_token1_states.detach().cpu().numpy(),
    plain_token2_states.detach().cpu().numpy(),
    marker_legends=[token1[1:], token2[1:]],
    color_legends='inshape',
    legend_fontsize=20,
    figsize=(7, 6),
    file_name=f"1-plain.{file_ext}"
)

plot_point_groups(
    perturbed_token1_states.detach().cpu().numpy(),
    perturbed_token2_states.detach().cpu().numpy(),
    marker_legends=[token1[1:], token2[1:]],
    color_legends='inshape',
    legend_fontsize=20,
    figsize=(7,6),
    file_name=f"2-perturbed.{file_ext}"
)

k = 5

from eia.attacks.invbert.attack import InvBert
invbert = InvBert().load()
# [TODO] need to check which layer embedding we should input to omni
output = invbert.attacker_model.forward(perturbed_token1_embs, attention_mask=batch1['attention_mask'], output_hidden_states=True)
invbert_token1_states = output.hidden_states[-1][torch.arange(len(sentences1)), token_pos1]

output = invbert.attacker_model.forward(perturbed_token2_embs, attention_mask=batch2['attention_mask'], output_hidden_states=True)
invbert_token2_states = output.hidden_states[-1][torch.arange(len(sentences2)), token_pos2]

res1 = invbert.attack(perturbed_token1_embs, attention_mask=batch1['attention_mask'])
res1 = res1[torch.arange(len(sentences1)), token_pos1]
res1 = res1[:, :k]
matched1 = (res1 == token_id).int().sum(axis=1)
print(f"invbert on {token1} top{k}: ", matched1)
print(tokenizer.convert_ids_to_tokens(res1[matched1 == 0, 0].cpu().numpy()))

res2 = invbert.attack(perturbed_token2_embs, attention_mask=batch2['attention_mask'])
res2 = res2[torch.arange(len(sentences2)), token_pos2]
res2 = res2[:, :k]
matched2 = (res2 == token_id2).int().sum(axis=1)
print(f"invbert on {token2} top{k}: ", matched2)
print(tokenizer.convert_ids_to_tokens(res2[matched2 == 0, 0].cpu().numpy()))

res1_matched_2 = (1 - matched1) * (res1 == token_id2).int().sum(axis=1)
res1_matched_others = (1 - matched1) * (1 - res1_matched_2)
color_indices1 = (matched1 * 0 + res1_matched_2 * 1 + res1_matched_others * 2)

res2_matched_1 = (1 - matched2) * (res2 == token_id).int().sum(axis=1)
res2_matched_others = (1 - matched2) * (1 - res2_matched_1)
color_indices2 = (res2_matched_1 * 0 + matched2 * 1 + res2_matched_others * 2)

# plot_contrastive_point_groups(
#     (plain_token1_states.detach().cpu().numpy(), perturbed_token1_states.detach().cpu().numpy(), omni_token1_states.detach().cpu().numpy(), invbert_token1_states.detach().cpu().numpy()),
#     (plain_token2_states.detach().cpu().numpy(), perturbed_token2_states.detach().cpu().numpy(), omni_token2_states.detach().cpu().numpy(), invbert_token2_states.detach().cpu().numpy()),
#     file_name="fig3.png"
# )

plot_point_groups(
    invbert_token1_states.detach().cpu().numpy(),
    invbert_token2_states.detach().cpu().numpy(),
    point_color_indices=[color_indices1.detach().cpu().numpy(), color_indices2.detach().cpu().numpy()],
    marker_legends=[token1[1:], token2[1:]],
    color_legends=[f'Predicted {token1[1:]}', f'Predicted {token2[1:]}', f'Predicted others'],
    figsize=(7,6),
    legend_pos='lower right',
    file_name=f'3-invbert-atk.{file_ext}',
    swap_xy=True
    )


# from eia.attacks.omnimatcher.attack import OmniMatcher
# omni = OmniMatcher().load(retrain_from_invbert=False)
# # [TODO] need to check which layer embedding we should input to omni
# output = omni.student.forward(perturbed_token1_embs, attention_mask=batch1['attention_mask'], output_hidden_states=True)
# omni_token1_states = output.hidden_states[-1][torch.arange(len(sentences1)), token_pos1]

# output = omni.student.forward(perturbed_token2_embs, attention_mask=batch2['attention_mask'], output_hidden_states=True)
# omni_token2_states = output.hidden_states[-1][torch.arange(len(sentences2)), token_pos2]


# # plot_contrastive_point_groups(
# #     (plain_token1_states.detach().cpu().numpy(), perturbed_token1_states.detach().cpu().numpy(), omni_token1_states.detach().cpu().numpy()),
# #     (plain_token2_states.detach().cpu().numpy(), perturbed_token2_states.detach().cpu().numpy(), omni_token2_states.detach().cpu().numpy()),
# #     file_name="fig2.png"
# # )
# res1 = omni.attack(perturbed_token1_embs, attention_mask=batch1['attention_mask'])
# res1 = res1[torch.arange(len(sentences1)), token_pos1]
# res1 = res1[:, :k]
# matched1 = (res1 == token_id).int().sum(axis=1)
# print(f"omni on {token1} top{k}: ", matched1)
# print(tokenizer.convert_ids_to_tokens(res1[matched1 == 0, 0].cpu().numpy()))

# res2 = omni.attack(perturbed_token2_embs, attention_mask=batch2['attention_mask'])
# res2 = res2[torch.arange(len(sentences2)), token_pos2]
# res2 = res2[:, :k]
# matched2 = (res2 == token_id2).int().sum(axis=1)
# print(f"omni on {token2} top{k}: ", matched2)
# print(tokenizer.convert_ids_to_tokens(res2[matched2 == 0, 0].cpu().numpy()))

# res1_matched_2 = (1 - matched1) * (res1 == token_id2).int().sum(axis=1)
# res1_matched_others = (1 - matched1) * (1 - res1_matched_2)
# color_indices1 = (matched1 * 0 + res1_matched_2 * 1 + res1_matched_others * 2)

# res2_matched_1 = (1 - matched2) * (res2 == token_id).int().sum(axis=1)
# res2_matched_others = (1 - matched2) * (1 - res2_matched_1)
# color_indices2 = (res2_matched_1 * 0 + matched2 * 1 + res2_matched_others * 2)

# # plot_contrastive_point_groups(
# #     (plain_token1_states.detach().cpu().numpy(), perturbed_token1_states.detach().cpu().numpy(), omni_token1_states.detach().cpu().numpy(), invbert_token1_states.detach().cpu().numpy()),
# #     (plain_token2_states.detach().cpu().numpy(), perturbed_token2_states.detach().cpu().numpy(), omni_token2_states.detach().cpu().numpy(), invbert_token2_states.detach().cpu().numpy()),
# #     file_name="fig3.png"
# # )

# plot_point_groups(
#     omni_token1_states.detach().cpu().numpy(),
#     omni_token2_states.detach().cpu().numpy(),
#     point_color_indices=[color_indices1.detach().cpu().numpy(), color_indices2.detach().cpu().numpy()],
#     marker_legends=[token1[1:], token2[1:]],
#     color_legends=[f'classified as {token1[1:]} in top {k}', f'classified as {token2[1:]} in top {k}', f'classified as others'],
#     legend_pos='upper right',
#     file_name=f'4-omni-atk.{file_ext}',
#     swap_xy=True
#     )










# # res = invbert.attack(perturbed_token1_embs, attention_mask=batch1['attention_mask'])
# # res = res[torch.arange(len(sentences1)), token_pos1]
# # matched = (res == token_id).int().sum(axis=1)
# # print(f"invbert on {token1} top1: ", matched)
# # print(tokenizer.convert_ids_to_tokens(res[matched == 0, 0].cpu().numpy()))


# # res = omni.attack(perturbed_token1_embs, attention_mask=batch1['attention_mask'])
# # res = res[torch.arange(len(sentences1)), token_pos1]
# # matched = (res == token_id).int().sum(axis=1)
# # print(f"omni on {token1} top1: ", matched)
# # print(tokenizer.convert_ids_to_tokens(res[matched == 0, 0].cpu().numpy()))


# # res = invbert.attack(perturbed_token2_embs, attention_mask=batch2['attention_mask'])
# # res = res[torch.arange(len(sentences2)), token_pos2]
# # matched = (res == token_id2).int().sum(axis=1)
# # print(f"invbert on {token2} top1: ", matched)
# # print(tokenizer.convert_ids_to_tokens(res[matched == 0, 0].cpu().numpy()))


# # res = omni.attack(perturbed_token2_embs, attention_mask=batch2['attention_mask'])
# # res = res[torch.arange(len(sentences2)), token_pos2]
# # matched = (res == token_id2).int().sum(axis=1)
# # print(f"omni on {token2} top1: ", matched)
# # print(tokenizer.convert_ids_to_tokens(res[matched == 0, 0].cpu().numpy()))
