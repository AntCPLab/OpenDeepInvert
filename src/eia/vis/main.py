import torch
from transformers import AutoModel, AutoTokenizer
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import numpy as np

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

from eia.vis import plot_point_groups, plot_contrastive_point_groups

file_ext = 'png'
# file_ext = 'pdf'

n_neighbors = 20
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

# tsne = TSNE(n_components=2, perplexity=30, random_state=42)
# proj = tsne.fit_transform(selected_vecs)          # (101, 2)


# tokens = [tokenizer.convert_ids_to_tokens(i) for i in selected_ids]
# colors = ['red'] + ['steelblue']*n_neighbors             

# plt.figure(figsize=(10, 8))
# plt.scatter(proj[:,0], proj[:,1], c=colors, alpha=0.8)

# for txt, (x,y), c in zip(tokens, proj, colors):
#     plt.text(x, y, txt, fontsize=9, color=c)

# plt.title(f't-SNE of "{target_token}" and its nearest tokens')
# plt.axis('off')
# plt.tight_layout()
# plt.show()


from eia.defenses.auto_defense import AutoDefense
from eia.utils.manager import get_manager
manager = get_manager({'app_name': 'obfuslm',
                        'model_name': 'roberta-base',
                        'task_name': 'sst2',
                        'output_base_dir': './save/models',
                        'saved_epochs': 3,
                        'seed': 0})
defense1 = (
            AutoDefense
            .from_name('obfuslm')
            .load()
            .hook_model()
            .set_mode("eval")
        )


defense1.set_defend_layer(-1)
batch = {}
batch['input_ids'] = defense1.original_to_shuffled(torch.as_tensor(selected_ids).unsqueeze(1))
batch['attention_mask'] = torch.ones_like(batch['input_ids'])

hidden_states1 = defense1.defend(batch)[0].squeeze(1).detach().cpu()
print(hidden_states1.shape)

# hidden_states1= hidden_states1 / hidden_states1.norm(dim=1, keepdim=True)
hidden_states1 = hidden_states1.numpy().astype('float64')


# defense2 = (
#             AutoDefense
#             .from_name('obfuslm')
#             .load(branch='shadow')
#             .hook_model()
#             .set_mode("eval")
#             .set_defend_layer(3)
#         )
# batch = {}
# batch['input_ids'] = defense2.original_to_shuffled(torch.as_tensor(selected_ids).unsqueeze(1))
# batch['attention_mask'] = torch.ones_like(batch['input_ids'])

# hidden_states2 = defense2.defend(batch).squeeze(1).detach().cpu()
# print(hidden_states2.shape)

# # hidden_states2= hidden_states2 / hidden_states2.norm(dim=1, keepdim=True)
# hidden_states2 = hidden_states2.numpy().astype('float64')




# vecs = np.concatenate([selected_vecs, hidden_states1, hidden_states2], axis=0)

# tsne = TSNE(n_components=2, perplexity=20, random_state=42)
# proj = tsne.fit_transform(vecs)          # (101, 2)


# tokens = [tokenizer.convert_ids_to_tokens(i) for i in selected_ids] * 3
# colors = ['orange'] + ['green']*n_neighbors + ['cyan'] + [''] * n_neighbors  + ['yellow'] + ['gray'] * n_neighbors         # use red for apple

# plt.figure(figsize=(10, 8))
# plt.scatter(proj[:,0], proj[:,1], c=colors, alpha=0.8)

# for txt, (x,y), c in zip(tokens, proj, colors):
#     plt.text(x, y, txt, fontsize=9, color=c)

# plt.title(f't-SNE of "{token1}" and its nearest tokens')
# plt.axis('off')
# plt.tight_layout()
# plt.show()

color_indices1 = [0] + [1] * n_neighbors
color_indices2 = [2] + [3] * n_neighbors
plot_point_groups(
    selected_vecs,
    hidden_states1,
    group_marker_indices=[3, 4],
    point_color_indices=[color_indices1, color_indices2],
    marker_legends=[f'Original Embeddings', 'Obfuscated Embeddings'],
    color_legends=[f'"audience"', f'neighbors of "audience"', f'obfuscated "audience"', f'obfuscated neighbors of "audience"'],
    point_text=[tokenizer.convert_ids_to_tokens(i)[1:] for i in selected_ids] * 2,
    legend_pos='upper left',
    file_name=f'0-neighbors.{file_ext}',
)




# sentences1 = [
#     "The shirt shrank after one hot wash.",
#     "She ironed her white shirt carefully.",
#     "Sweat soaked his workout shirt quickly.",
#     "My shirt pocket hides a tiny pen.",
#     "The striped shirt matches your tie.",
#     "He spilled coffee on my new shirt.",
#     "Fold the shirt neatly before packing.",
#     "A breeze lifted her silk shirt.",
#     "This shirt feels softer than cashmere.",
#     "His shirt buttons gleamed under sunlight.",
#     "I lost my favorite vintage shirt.",
#     "The blue shirt faded to gray.",
#     "She embroidered initials onto his shirt.",
#     "Please tuck your shirt for photos.",
#     "The shirt clings when it’s humid.",
#     "Rain drenched his cotton shirt instantly.",
#     "The store discounted every flannel shirt.",
#     "He designed that graphic shirt himself.",
#     "Your shirt smells like lavender soap.",
#     "The shirt’s collar is fraying badly.",
#     "She borrowed my dress shirt yesterday.",
#     "The shirt arrived in recyclable packaging.",
#     "His shirt ripped during the hike.",
#     "I outgrew that childhood shirt fast.",
#     "Dust covered the abandoned work shirt.",
#     "The shirt’s tag itches my neck.",
#     "Hang the shirt outside to dry.",
#     "Each contestant received a team shirt.",
#     "Her sequined shirt sparkled onstage.",
#     "The baby’s shirt features tiny dinosaurs.",
#     "Steam erased wrinkles from the shirt.",
#     "He autographed a fan’s concert shirt.",
#     "The shirt absorbed bright red paint.",
#     "She wears a different shirt daily.",
#     "My lucky shirt guaranteed victory again.",
#     "The detective noticed blood on shirt.",
#     "Replace missing buttons on the shirt.",
#     "His shirt smelled of campfire smoke.",
#     "This linen shirt feels wonderfully cool.",
#     "The shirt fluttered on the clothesline.",
#     "I packed an extra shirt for emergencies.",
#     "Your shirt complements those dark jeans.",
#     "The shirt survived countless washes.",
#     "He pressed each shirt with precision.",
#     "Donate any unworn shirt to charity.",
#     "The magician pulled doves from shirt sleeves.",
#     "A ketchup stain ruined her shirt.",
#     "The shirt squeaked against the vinyl seat.",
#     "My shirt glows under blacklight.",
#     "She swapped shirt after the game.",
#     "The shirt hugged his broad shoulders.",
#     "Cold wind whipped through his thin shirt.",
#     "That shirt’s fabric resists wrinkles well.",
#     "He mended the torn shirt cuff.",
#     "The white shirt glimmered in moonlight.",
#     "I misplaced the rehearsal shirt again.",
#     "Her Hawaiian shirt brightened the office.",
#     "The shirt contained a hidden pocket.",
#     "Starched shirt collars feel too stiff.",
#     "The toddler painted handprints on shirt.",
#     "He draped a wet shirt over radiator.",
#     "This plaid shirt never goes out of style.",
#     "Sweatbands matched the team’s warm-up shirt.",
#     "The shirt smelled minty after washing.",
#     "Please recycle the shirt’s plastic wrapper.",
#     "A tiny moth chewed holes in shirt.",
#     "The shirt’s fabric shimmered under LEDs.",
#     "She packed a silk shirt for dinner.",
#     "My shirt buttons popped during lunch.",
#     "The mechanic’s shirt was stained black.",
#     "That shirt reeked of gasoline fumes.",
#     "The shirt resisted dirt surprisingly well.",
#     "I admired your astronaut-print shirt today.",
#     "The shirt stuck to her sunburned back.",
#     "His shirt collar hid a microphone.",
#     "The shirt dried quickly in desert heat.",
#     "She tied the oversized shirt at waist.",
#     "The shirt’s label recommends cold water.",
#     "He auctioned a signed championship shirt.",
#     "The shirt displayed retro video-game art.",
#     "My shirt sleeves keep unrolling annoyingly.",
#     "The chef’s white shirt stayed spotless.",
#     "Rainbows reflected off her holographic shirt.",
#     "The shirt smelled smoky after bonfire.",
#     "He layered a hoodie over shirt.",
#     "The crisp shirt completed her outfit.",
#     "Please bleach that stained shirt gently.",
#     "His shirt pocket held secret notes.",
#     "The artist splattered paint across shirt.",
#     "The shirt wrinkled inside packed suitcase.",
#     "She lost the shirt’s extra button.",
#     "The concert shirt sold out fast.",
#     "He flaunted a neon mesh shirt.",
#     "The shirt absorbed spilled soda instantly.",
#     "Fold shirt by color for organization.",
#     "My shirt felt damp from fog.",
#     "The tailor shortened the shirt hem.",
#     "Her shirt slogan promoted recycling.",
#     "Tear gas soaked into protesters’ shirt.",
#     "The shirt glowed softly at dusk."
# ]

# sentences2 = [
#     "The sweater shrank after one hot wash.",
#     "She ironed her white sweater carefully.",
#     "Sweat soaked his workout sweater quickly.",
#     "My sweater pocket hides a tiny pen.",
#     "The striped sweater matches your tie.",
#     "He spilled coffee on my new sweater.",
#     "Fold the sweater neatly before packing.",
#     "A breeze lifted her silk sweater.",
#     "This sweater feels softer than cashmere.",
#     "His sweater buttons gleamed under sunlight.",
#     "I lost my favorite vintage sweater.",
#     "The blue sweater faded to gray.",
#     "She embroidered initials onto his sweater.",
#     "Please tuck your sweater for photos.",
#     "The sweater clings when it is humid.",
#     "Rain drenched his cotton sweater instantly.",
#     "The store discounted every flannel sweater.",
#     "He designed that graphic sweater himself.",
#     "Your sweater smells like lavender soap.",
#     "The sweater's collar is fraying badly.",
#     "She borrowed my dress sweater yesterday.",
#     "The sweater arrived in recyclable packaging.",
#     "His sweater ripped during the hike.",
#     "I outgrew that childhood sweater fast.",
#     "Dust covered the abandoned work sweater.",
#     "The sweater's tag itches my neck.",
#     "Hang the sweater outside to dry.",
#     "Each contestant received a team sweater.",
#     "Her sequined sweater sparkled onstage.",
#     "The baby's sweater features tiny dinosaurs.",
#     "Steam erased wrinkles from the sweater.",
#     "He autographed a fan's concert sweater.",
#     "The sweater absorbed bright red paint.",
#     "She wears a different sweater daily.",
#     "My lucky sweater guaranteed victory again.",
#     "The detective noticed blood on sweater.",
#     "Replace missing buttons on the sweater.",
#     "His sweater smelled of campfire smoke.",
#     "This linen sweater feels wonderfully cool.",
#     "The sweater fluttered on the clothesline.",
#     "I packed an extra sweater for emergencies.",
#     "Your sweater complements those dark jeans.",
#     "The sweater survived countless washes.",
#     "He pressed each sweater with precision.",
#     "Donate any unworn sweater to charity.",
#     "The magician pulled doves from sweater sleeves.",
#     "A ketchup stain ruined her sweater.",
#     "The sweater squeaked against the vinyl seat.",
#     "My sweater glows under blacklight.",
#     "She swapped sweater after the game.",
#     "The sweater hugged his broad shoulders.",
#     "Cold wind whipped through his thin sweater.",
#     "That sweater's fabric resists wrinkles well.",
#     "He mended the torn sweater cuff.",
#     "The white sweater glimmered in moonlight.",
#     "I misplaced the rehearsal sweater again.",
#     "Her Hawaiian sweater brightened the office.",
#     "The sweater contained a hidden pocket.",
#     "Starched sweater collars feel too stiff.",
#     "The toddler painted handprints on sweater.",
#     "He draped a wet sweater over radiator.",
#     "This plaid sweater never goes out of style.",
#     "Sweatbands matched the team's warm-up sweater.",
#     "The sweater smelled minty after washing.",
#     "Please recycle the sweater's plastic wrapper.",
#     "A tiny moth chewed holes in sweater.",
#     "The sweater's fabric shimmered under LEDs.",
#     "She packed a silk sweater for dinner.",
#     "My sweater buttons popped during lunch.",
#     "The mechanic's sweater was stained black.",
#     "That sweater reeked of gasoline fumes.",
#     "The sweater resisted dirt surprisingly well.",
#     "I admired your astronaut-print sweater today.",
#     "The sweater stuck to her sunburned back.",
#     "His sweater collar hid a microphone.",
#     "The sweater dried quickly in desert heat.",
#     "She tied the oversized sweater at waist.",
#     "The sweater's label recommends cold water.",
#     "He auctioned a signed championship sweater.",
#     "The sweater displayed retro video-game art.",
#     "My sweater sleeves keep unrolling annoyingly.",
#     "The chef's white sweater stayed spotless.",
#     "Rainbows reflected off her holographic sweater.",
#     "The sweater smelled smoky after bonfire.",
#     "He layered a hoodie over sweater.",
#     "The crisp sweater completed her outfit.",
#     "Please bleach that stained sweater gently.",
#     "His sweater pocket held secret notes.",
#     "The artist splattered paint across sweater.",
#     "The sweater wrinkled inside packed suitcase.",
#     "She lost the sweater's extra button.",
#     "The concert sweater sold out fast.",
#     "He flaunted a neon mesh sweater.",
#     "The sweater absorbed spilled soda instantly.",
#     "Fold sweater by color for organization.",
#     "My sweater felt damp from fog.",
#     "The tailor shortened the sweater hem.",
#     "Her sweater slogan promoted recycling.",
#     "Tear gas soaked into protesters' sweater.",
#     "The sweater glowed softly at dusk."
# ]

# sentences1 = [
#     "I binge old horror movies every Halloween night.",
#     "Classic movies always calm my restless mind.",
#     "She collects posters from vintage sci-fi movies.",
#     "Streaming platforms drop new movies each Friday.",
#     "We debate foreign movies at the film club.",
#     "Animated movies evoke childhood memories for me.",
#     "Critics praised the indie movies premiering at Sundance.",
#     "Dad reviews movies on his small cinema blog.",
#     "Midnight movies attract crowds of eccentric fans.",
#     "Romance movies make my sister cry instantly.",
#     "Outdoor movies light up the summer park.",
#     "He prefers silent movies over modern blockbusters.",
#     "Documentary movies teach lessons textbooks skip.",
#     "Friends gathered for movies and homemade popcorn.",
#     "Award season spotlights the year's best movies.",
#     "Foreign language movies need proper subtitles.",
#     "She studies gender roles within classic movies.",
#     "Airplanes now offer hundreds of streaming movies.",
#     "We rewatch holiday movies every snowy December.",
#     "His bookshelf overflows with movies on Blu-ray.",
#     "Late-night comedies beat sad movies for me.",
#     "They whispered during boring movies at cinema.",
#     "Cult movies gain passionate followers over time.",
#     "Kids enjoy animated superhero movies on weekends.",
#     "He directs student movies with borrowed cameras.",
#     "Retro drive-in theaters screen double-feature movies.",
#     "Science fiction movies inspire technological breakthroughs.",
#     "My grandparents rewatch black-and-white movies happily.",
#     "Streaming bundles make movies affordable again.",
#     "Summer camp hosts outdoor movies under stars.",
#     "Her journal lists movies watched each month.",
#     "Disaster movies often exaggerate scientific facts.",
#     "We trade DVDs of rare foreign movies.",
#     "Comic conventions preview upcoming superhero movies.",
#     "Rainy days call for cozy blanket movies.",
#     "He quotes lines from gangster movies constantly.",
#     "Libraries lend free movies alongside books.",
#     "Documentary movies revealed hidden environmental crises.",
#     "Air-conditioned theaters saved us during summer movies.",
#     "She sketches costumes inspired by fantasy movies.",
#     "Critics argue whether remade movies lack originality.",
#     "Classic Christmas movies play on every channel.",
#     "I love analyzing dream sequences in movies.",
#     "They marathon Marvel movies before each sequel.",
#     "Outdoor projectors transform backyards into mini movies.",
#     "He edits trailers for upcoming blockbuster movies.",
#     "Foreign festivals showcase subtitled art-house movies.",
#     "Streaming algorithms recommend endless thriller movies.",
#     "She teaches a course about silent movies.",
#     "Horror movies rarely scare my fearless brother.",
#     "We bought tickets for two back-to-back movies.",
#     "Historical movies often compress complex events.",
#     "Retro VHS tapes preserve forgotten movies.",
#     "He composes music scores for indie movies.",
#     "Animated stop-motion movies require meticulous craftsmanship.",
#     "Local cinemas host charity screenings of movies.",
#     "She prefers movies with ambiguous endings.",
#     "Classic western movies feature iconic standoffs.",
#     "Late fees vanished when libraries digitized movies.",
#     "They host trivia nights about '90s movies.",
#     "My playlist includes soundtracks from Pixar movies.",
#     "Streaming wars flood viewers with original movies.",
#     "We debate plot holes in time-travel movies.",
#     "Documentary movies can influence public policy decisions.",
#     "He organizes community votes for outdoor movies.",
#     "Rom-com movies lighten stressful exam weeks.",
#     "Vintage posters celebrate Golden Age movies.",
#     "She researches color symbolism in noir movies.",
#     "War movies often glorify flawed heroes.",
#     "Animated musical movies delight both kids and adults.",
#     "Airlines censor certain scenes from onboard movies.",
#     "They filmed student movies on smartphone cameras.",
#     "Classic monster movies used practical effects creatively.",
#     "Streaming queues hold countless unwatched movies.",
#     "He collects memorabilia from cult horror movies.",
#     "Christmas sweaters feature quotes from holiday movies.",
#     "Silent movies rely on exaggerated facial expressions.",
#     "We host potluck nights with foreign movies.",
#     "Documentary movies expose hidden social injustices.",
#     "Retro cinemas screen black-and-white comedy movies.",
#     "She laughs hardest at slapstick movies.",
#     "Epic fantasy movies require massive budgets.",
#     "Drive-in movies revive nostalgic family traditions.",
#     "He schedules weekly dates around new movies.",
#     "Streaming bundles combine sports and blockbuster movies.",
#     "They cosplay characters from classic adventure movies.",
#     "AirPods enhance immersion during mobile movies.",
#     "Teachers show historical movies to inspire discussion.",
#     "Mystery movies keep audiences guessing endings.",
#     "We exchanged reviews of last year’s movies.",
#     "Her podcast analyzes feminist themes in movies.",
#     "Foreign horror movies often feel truly terrifying.",
#     "Outdoor festivals project movies onto warehouse walls.",
#     "He binges martial-arts movies on rainy Sundays.",
#     "Classic Disney movies shaped my childhood dreams.",
#     "The critics' circle awarded three indie movies.",
#     "Streaming queues sometimes feel like infinite movies.",
#     "She storyboarded scenes for animated short movies.",
#     "IMAX screens amplify the spectacle of movies.",
#     "Fans debate plot twists in Nolan's movies.",
# ]

# sentences2 = [
#     "AI-assisted filmmakers generate storyboards instantly from rough text descriptions.",
#     "Independent filmmakers often crowdfund their projects through passionate online communities.",
#     "Talented filmmakers study lighting to enhance every emotional moment onscreen.",
#     "Documentary filmmakers traveled across deserts to capture endangered wildlife behavior.",
#     "Emerging filmmakers shared cameras, microphones, and lunch during their first shoot.",
#     "Many filmmakers idolize Kubrick for his precise cinematic compositions.",
#     "Student filmmakers converted the basement into a temporary green-screen studio.",
#     "Experimental filmmakers combine animation, dance, and poetry in bold shorts.",
#     "Environmental filmmakers risk harsh weather to reveal glacier collapse.",
#     "Young filmmakers edited footage overnight before festival submission deadlines.",
#     "Award-winning filmmakers thanked their crews during heartfelt acceptance speeches.",
#     "Digital filmmakers rely heavily on color grading software for mood.",
#     "Visionary filmmakers often break conventional narrative structures completely.",
#     "Horror filmmakers know silence can be scarier than screams.",
#     "Queer filmmakers create authentic stories that dismantle stereotypes worldwide.",
#     "Veteran filmmakers mentor newcomers, sharing decades of practical tricks.",
#     "Urban filmmakers used drones to showcase neon cityscapes at dusk.",
#     "Historical filmmakers consult archivists to maintain factual accuracy.",
#     "Animation filmmakers design expressive eyes to convey subtle feelings.",
#     "Thriller filmmakers manipulate pacing to keep audiences breathless.",
#     "Aspiring filmmakers watch classic movies frame by frame for education.",
#     "Science-fiction filmmakers imagine technologies that later inspire real engineers.",
#     "Mobile filmmakers shoot entire features using smartphones and gimbals.",
#     "Festival programmers champion underrepresented filmmakers every year.",
#     "Rural filmmakers turn barns into affordable soundstages for indie dramas.",
#     "Adventure filmmakers camp on cliffs to film sunrise sequences.",
#     "Comedy filmmakers understand timing is everything for genuine laughter.",
#     "Music-video filmmakers collaborate with choreographers for dynamic visuals.",
#     "Resourceful filmmakers repurpose thrift-store props to stretch budgets.",
#     "Feminist filmmakers highlight women's resilience through intimate storytelling.",
#     "Fantasy filmmakers craft elaborate costumes filled with intricate embroidery.",
#     "Satire filmmakers push boundaries by exaggerating political absurdities.",
#     "Noir filmmakers prefer high-contrast lighting for mysterious atmospheres.",
#     "Student filmmakers shared storyboards during chaotic cafeteria meetings.",
#     "Award committees sometimes overlook deserving filmmakers due to politics.",
#     "Commercial filmmakers juggle client demands and artistic integrity daily.",
#     "Diaspora filmmakers explore identity conflicts across multiple cultures.",
#     "Sports filmmakers capture slow-motion triumphs and heartbreaking defeats.",
#     "Kids acting camps often invite filmmakers for inspirational workshops.",
#     "Silent-film revivalists inspire modern filmmakers to rethink dialogue.",
#     "Culinary filmmakers showcase sizzling dishes with macro lens shots.",
#     "Biopic filmmakers must balance truth with compelling drama.",
#     "VR filmmakers experiment with 360-degree narratives and spatial sound.",
#     "Wildlife filmmakers wait patiently for that perfect elusive moment.",
#     "Romantic filmmakers chase golden-hour light for dreamy backdrops.",
#     "Local filmmakers premiered their short film in a renovated warehouse.",
#     "Underground filmmakers reject traditional distribution, favoring online platforms.",
#     "Headhunters scout promising filmmakers at student showcase screenings.",
#     "Indigenous filmmakers preserve oral traditions through cinematic archives.",
#     "Global health organizations fund filmmakers documenting medical breakthroughs.",
#     "War-zone filmmakers wear protective gear while filming frontline stories.",
#     "Stop-motion filmmakers painstakingly adjust puppets for each frame.",
#     "New-media filmmakers integrate interactive elements into their stories.",
#     "Surrealist filmmakers blur reality and imagination in vivid montages.",
#     "Oceanic filmmakers dive with sharks to record conservation footage.",
#     "Road-trip filmmakers chase open highways and unexpected encounters.",
#     "Fashion filmmakers blend couture and narrative to promote new collections.",
#     "Genre-bending filmmakers attract cult followings despite limited releases.",
#     "Campus filmmakers transform garages into editing suites.",
#     "Social-justice filmmakers amplify marginalized voices on-screen.",
#     "Arctic filmmakers endure subzero winds to document polar bears.",
#     "Human-rights filmmakers often face censorship and travel restrictions.",
#     "Dance filmmakers synchronize camera movement with performers' rhythms.",
#     "Mystery filmmakers sprinkle clues subtly to reward attentive viewers.",
#     "Microbudget filmmakers rely on natural light and volunteer actors.",
#     "Military historians advise filmmakers on authentic battlefield tactics.",
#     "Space exploration fascinates filmmakers seeking otherworldly visuals.",
#     "Art-house filmmakers favor long takes over rapid cuts.",
#     "Hybrid filmmakers merge documentary realism with fictional narratives.",
#     "Eco-horror filmmakers warn about climate change through chilling allegories.",
#     "Mountain filmmakers lug heavy gear to extreme altitudes.",
#     "Local governments sometimes sponsor filmmakers to boost tourism.",
#     "Renaissance fairs attract period filmmakers looking for ready-made sets.",
#     "Dark comedy filmmakers balance tragedy and humor delicately.",
#     "Urban youth programs teach aspiring filmmakers basic editing skills.",
#     "Veteran filmmakers love reminiscing about shooting on actual film stock.",
#     "Dance-hall scenes challenge filmmakers to coordinate complex crane shots.",
#     "Low-light techniques fascinate experimental filmmakers endlessly.",
#     "Alpinist filmmakers secure cameras on helmets for thrilling POV footage.",
#     "Crowdfunding platforms empower grassroots filmmakers to retain creative control and ownership.",
#     "Eco-friendly filmmakers choose LED lighting to reduce energy consumption.",
#     "Faith-based filmmakers focus on uplifting, family-friendly narratives.",
#     "Martial-arts filmmakers choreograph fights weeks before principal photography.",
#     "Horror-comedy filmmakers combine jump scares with ridiculous punchlines.",
#     "Humanist filmmakers emphasize empathy above spectacle.",
#     "Start-up incubators occasionally sponsor tech-savvy filmmakers.",
#     "Diaspora filmmakers translate scripts into multiple languages for inclusivity.",
#     "Experimental filmmakers sometimes project films onto water screens.",
#     "Film schools host competitions where young filmmakers present rough cuts.",
#     "Suburban filmmakers transform garages into editing suites.",
#     "Political filmmakers risk threats while exposing corruption.",
#     "Eclectic soundtracks differentiate visionary filmmakers from mainstream peers.",
#     "Social media helps independent filmmakers find global audiences quickly.",
#     "Underground filmmakers prefer midnight screenings at art theaters.",
#     "Legendary filmmakers inspire countless biographies and documentaries.",
#     "Virtual production techniques excite many futuristic filmmakers.",
#     "Archival footage often saves filmmakers time and resources.",
#     "Multicultural festivals celebrate filmmakers from every continent.",
#     "Cloud collaboration tools enable remote filmmakers to work seamlessly.",
#     "Award ceremonies motivate emerging filmmakers to keep creating stories."
# ]

# sentences1 = [
#     "The children packed their backpacks before school.",
#     "Many artists find their inspiration in nature.",
#     "Soldiers marched proudly with their flags waving.",
#     "Visitors admired their beautiful garden at sunset.",
#     "The students submitted their essays early.",
#     "Clouds drifted across the sky, hiding their silver linings.",
#     "Parents applauded when their kids performed on stage.",
#     "The cats groomed their fur beside the window.",
#     "Engineers tested their prototype all night.",
#     "Friends shared stories about their summer adventures.",
#     "Travelers unpacked their souvenirs after returning home.",
#     "Birds built nests for their tiny chicks.",
#     "Musicians tuned their instruments backstage quietly.",
#     "The hikers checked their maps before continuing.",
#     "Farmers harvested their crops before the storm.",
#     "Gamers celebrated achieving their highest score.",
#     "Actors rehearsed lines, perfecting their performance.",
#     "Bees buzzed around gathering their precious pollen.",
#     "Athletes tightened their shoelaces anxiously.",
#     "The team reviewed their strategy during halftime.",
#     "Writers revised their manuscripts repeatedly.",
#     "Photographers adjusted their lenses for clarity.",
#     "Astronauts secured their helmets before liftoff.",
#     "Students displayed their science projects proudly.",
#     "Dancers synchronized their movements gracefully.",
#     "The couple planned their wedding on a beach.",
#     "Designers showcased their latest collection online.",
#     "Researchers published their findings in journals.",
#     "Neighbors painted their fences bright blue.",
#     "Gardeners watered their roses at dawn.",
#     "Chefs sharpened their knives for service.",
#     "Volunteers donated their time to the shelter.",
#     "Owls hooted while hiding in their nests.",
#     "Sailors raised their anchor at sunrise.",
#     "Programmers updated their code after testing.",
#     "Tourists captured their memories in photographs.",
#     "Children splashed in puddles, drenching their boots.",
#     "Doctors reviewed their patients' charts carefully.",
#     "Artists cleaned their brushes after painting.",
#     "Parents discussed their weekend plans over coffee.",
#     "Students packed away their textbooks for summer.",
#     "Athletes celebrated their victory with confetti.",
#     "The puppies wagged their tails excitedly.",
#     "Bakers cooled their bread on racks.",
#     "Drivers checked their mirrors before merging.",
#     "Dogs barked, guarding their territory fiercely.",
#     "Climbers secured their ropes before ascending.",
#     "Shoppers compared prices for their groceries.",
#     "Musicians recorded their debut album.",
#     "Librarians organized their shelves alphabetically.",
#     "The kids cherished their new bicycles.",
#     "Friends relived their memories through photos.",
#     "Senators defended their proposals passionately.",
#     "Bees protected their hive from intruders.",
#     "Fishermen repaired their nets at dusk.",
#     "Students shared their notes before exams.",
#     "Athletes pushed beyond their limits.",
#     "Travelers extended their visas easily.",
#     "Campers extinguished their fire carefully.",
#     "Researchers tested their hypothesis rigorously.",
#     "Artists displayed their portraits in galleries.",
#     "Nurses updated their shift reports.",
#     "Dogs buried their bones in sand.",
#     "Tenants renewed their leases early.",
#     "Players practiced their serves daily.",
#     "Pilots announced their flight path calmly.",
#     "Parents admired their baby's smile.",
#     "Writers drafted their opening chapters.",
#     "Teachers posted their grades online.",
#     "Tourists lost their way downtown.",
#     "Scientists defended their conclusions confidently.",
#     "Engineers presented their designs clearly.",
#     "Students praised their mentor warmly.",
#     "Hikers packed their tents tightly.",
#     "Chefs plated their dishes artistically.",
#     "Mechanics inspected their tools thoroughly.",
#     "Friends booked their tickets together.",
#     "Birds stretched their wings before migration.",
#     "Investors diversified their portfolios cautiously.",
#     "Children colored their drawings brightly.",
#     "Developers deployed their app successfully.",
#     "Gardeners trimmed their hedges neatly.",
#     "Photographers edited their images overnight.",
#     "Athletes maintained their fitness routines.",
#     "Designers revised their blueprints.",
#     "Families celebrated their reunion joyfully.",
#     "Farmers rotated their crops annually.",
#     "Students practiced their speeches repeatedly.",
#     "Drivers paid their tolls electronically.",
#     "Shoppers carried their bags happily.",
#     "Journalists verified their sources carefully.",
#     "Entrepreneurs pitched their ideas confidently.",
#     "Cats sharpened their claws on posts.",
#     "Musicians sold their merchandise post-concert.",
#     "Children hung their stockings by fireplace.",
#     "Programmers documented their APIs thoroughly.",
#     "Soldiers saluted their commander respectfully.",
#     "Dancers showcased their talent onstage.",
#     "Riders fastened their helmets securely.",
#     "Friends toasted their successes together."
# ]

# sentences2 = [
#     "Always double-check your answers before submitting exams.",
#     "Please silence your phone during the performance.",
#     "The teacher praised your creative solution today.",
#     "I accidentally spilled coffee on your notebook.",
#     "Clouds reflected beautifully in your sunglasses' lenses.",
#     "Have you finished your project proposal yet?",
#     "Remember to water your plants every morning.",
#     "Lightning illuminated your smiling face briefly.",
#     "The chef seasoned your meal with fresh herbs.",
#     "Please update your software to the newest version.",
#     "Snowflakes landed gently on your wool hat.",
#     "I admire your dedication to daily exercise.",
#     "Don't forget your keys on the counter.",
#     "We recorded your presentation for remote viewers.",
#     "Sunrise painted your bedroom walls orange.",
#     "The librarian located your missing library card.",
#     "He applauded your quick thinking under pressure.",
#     "Upload your documents before midnight tonight.",
#     "I mailed your invitation this afternoon.",
#     "Rain soaked your shoes during the parade.",
#     "The barista spelled your name correctly today.",
#     "Music filled your apartment with cheerful vibes.",
#     "She borrowed your charger for an hour.",
#     "Check your email for the confirmation code.",
#     "I saved your seat near the window.",
#     "The storm delayed your evening flight again.",
#     "Please cite your sources in the bibliography.",
#     "We celebrated your promotion with cake.",
#     "Desert sand stung your eyes during travel.",
#     "The vet vaccinated your puppy this morning.",
#     "Stars mirrored your dreams in the night sky.",
#     "I appreciated your honesty about the mistake.",
#     "Please reset your password every three months.",
#     "Coffee stains marked your favorite textbook.",
#     "The coach reviewed your performance after practice.",
#     "I love your enthusiasm for learning languages.",
#     "Fog obscured your view of the valley.",
#     "Remember to renew your passport next week.",
#     "Sunlight warmed your shoulders on the hike.",
#     "Wind scattered your papers across the lawn.",
#     "Everyone admired your beautifully decorated cake.",
#     "The mechanic replaced your brake pads quickly.",
#     "I forwarded your request to the supervisor.",
#     "Please back up your data before formatting.",
#     "Thunder rattled your windows throughout the evening.",
#     "Teachers appreciate your respectful attitude.",
#     "Chocolate melted in your pocket yesterday.",
#     "Turn off your headlights during military blackout.",
#     "The nurse changed your bandages carefully.",
#     "I bookmarked your article for future reference.",
#     "The committee reviewed your grant application.",
#     "Hikers envied your lightweight camping gear.",
#     "Candles filled your room with lavender scent.",
#     "I admire your resilience during tough times.",
#     "Lightning destroyed your old modem yesterday.",
#     "The audience applauded your flawless solo.",
#     "Remove your shoes before entering the temple.",
#     "We postponed your appointment until Friday.",
#     "Autumn leaves decorated your driveway overnight.",
#     "Scientists published your findings in Nature.",
#     "I polished your silverware for dinner.",
#     "The judge granted your request for bail.",
#     "Birdsong awoke your senses at sunrise.",
#     "We celebrated your victory with fireworks.",
#     "Check your spelling before sending the email.",
#     "Moonlight highlighted your silhouette against dark trees.",
#     "I admired your patience while waiting.",
#     "The clerk stamped your passport efficiently.",
#     "Cats napped on your freshly folded laundry.",
#     "Please attach your resume to the application.",
#     "Snow muffled your footsteps along the trail.",
#     "The editor rejected your submission politely today.",
#     "Keep your voice low in the library.",
#     "Doctors monitored your heart rate closely.",
#     "I noticed your handwriting has improved.",
#     "The storm canceled your surfing lesson.",
#     "Please submit your expenses by noon.",
#     "Friends admired your courage during the speech.",
#     "The museum displayed your painting prominently.",
#     "Laughter filled your house on holidays.",
#     "Engineers enhanced your design with simulations.",
#     "The telegram confirmed your travel itinerary.",
#     "Sunflowers brightened your balcony this summer.",
#     "We tested your idea during the workshop.",
#     "Gentle music soothed your anxious mind.",
#     "I enjoyed your selection of vintage vinyl.",
#     "The letter confirmed your scholarship offer.",
#     "Please fasten your seatbelt before takeoff.",
#     "Thunder interrupted your afternoon picnic.",
#     "Neighbors appreciated your helpful attitude yesterday.",
#     "I loved your insight during the discussion.",
#     "Mist covered your campsite by dawn.",
#     "The coach corrected your posture gently.",
#     "Steam fogged your glasses while cooking.",
#     "We valued your feedback on the prototype.",
#     "Silence betrayed your presence in the corridor.",
#     "Spectators admired your flawless triple jump.",
#     "The tutorial clarified your confusion nicely.",
#     "Sunrise revived your energy for work.",
#     "I saved your voicemail as a keepsake."
# ]

# sentences1 = [
#     "Late-night cafes often play music softly to calm weary travelers.",
#     "Many cultures express their history through music and dance.",
#     "Students studied mathematics while gentle music filled the library.",
#     "The festival atmosphere improved whenever upbeat music started blaring.",
#     "Children giggled as bubble machines accompanied cheerful music in the park.",
#     "Grandparents reminisced about youth after hearing swing music again.",
#     "Road trips feel shorter when lively music blasts through speakers.",
#     "Gardeners trimmed roses while classical music drifted from headphones.",
#     "Artists splashed paint on canvases inspired by instrumental music playing nearby.",
#     "Hikers reached the summit, where distant music echoed from valley celebrations.",
#     "Restaurants attract customers by featuring live music on weekends.",
#     "Workout sessions become motivating when fast music sets the pace.",
#     "Sleep experts recommend calming music before bedtime routines.",
#     "Shoppers lingered longer because soothing music floated through aisles.",
#     "Cafeteria crowds quieted once soft background music began.",
#     "Videogames enhance immersion with dynamic music responding to actions.",
#     "Yoga classes synchronize breathing to tranquil music each morning.",
#     "Museum exhibits integrate ambient music to enhance visitor experience.",
#     "Commuters endured traffic peacefully thanks to relaxing music playlists.",
#     "Wedding guests cried when sentimental music accompanied the vows.",
#     "Street performers earned tips by blending fire tricks with music beats.",
#     "Movie trailers rely on dramatic music to build anticipation.",
#     "Farmers milked cows while country music played on radios.",
#     "Science experiments showed plants growing faster with certain music frequencies.",
#     "Language learners practiced pronunciation by singing foreign music aloud.",
#     "Glaciers crackled under drone footage paired with haunting music scores.",
#     "Runners maintained tempo following rhythmic music cues.",
#     "Holiday parties sparkle brighter when festive music fills halls.",
#     "Online advertisements use catchy music to remain memorable.",
#     "Therapists sometimes use improvisational music to unlock emotions.",
#     "Drivers kept alert during storms by blasting energetic music.",
#     "Bookstores create cozy ambiance using acoustic music and warm lights.",
#     "Astronauts wake up in orbit listening to requested music tracks.",
#     "Street markets bustle while traditional music blends with vendor shouts.",
#     "Fundraising videos tug hearts through poignant music underscoring stories.",
#     "Cats surprisingly relax when soft harp music is playing.",
#     "Historians decode ancient cultures through archeologically preserved music notation.",
#     "Video editors adjust cuts to align perfectly with music beats.",
#     "Teenagers craft identities around the music they adore.",
#     "Marathon organizers strategically position live music stations along routes.",
#     "Coffee artisans grind beans to the rhythm of lounge music.",
#     "Psychologists explore how music influences memory retention.",
#     "Hair salons set vibe by streaming upbeat pop music.",
#     "Fireworks displays synchronize bright explosions with orchestral music.",
#     "Chefs plated courses while jazz music colored the kitchen mood.",
#     "Political campaigns choose triumphant music for rally entrances.",
#     "Guests danced barefoot on sand as tropical music played.",
#     "Mobile apps recommend new music based on listening habits.",
#     "Libraries sometimes host noon concerts to celebrate music appreciation.",
#     "Gamers purchase skins inspired by famous music artists.",
#     "Podcasts often incorporate intro music to establish tone.",
#     "Tailors stitched garments while folk music floated from radios.",
#     "Birthday surprises feel incomplete without celebratory music blasting.",
#     "Speech therapists employ rhythmic music to improve stuttering control.",
#     "Tour buses guide tourists through cities with regional music commentary.",
#     "Architects design concert halls to optimize music acoustics.",
#     "Farm festivals invite local bands to provide music entertainment.",
#     "Meditation apps combine nature sounds with ethereal music loops.",
#     "Snowfall seemed magical when soft music accompanied the scenery.",
#     "Sports highlights become thrilling with high-energy music overlays.",
#     "Teachers rewarded class focus by playing requested music during projects.",
#     "Railway stations announce arrivals over background music chimes.",
#     "Technology conferences showcase innovations alongside pulsating music.",
#     "Painters hosted open studios with ambient music encouraging creativity.",
#     "Virtual reality experiences rely on spatial music to guide users.",
#     "Puppies calmed down after lullaby music filled the shelter.",
#     "National anthems represent patriotism through powerful music.",
#     "Festival-goers exchanged glow sticks in response to electronic music drops.",
#     "Car commercials dramatize horsepower using adrenaline-pumping music scores.",
#     "Dinosaurs roared in documentaries enhanced by orchestral music.",
#     "Charity galas raise funds while live music entertains donors.",
#     "Birdwatchers recorded chirps blending naturally with nearby music.",
#     "Bakery customers enjoyed samples as cheerful music played overhead.",
#     "Sailors eased night watch boredom by humming folk music.",
#     "Graduation ceremonies feel dignified thanks to processional music.",
#     "Fitness influencers film routines synced to copyright-free music.",
#     "Rainstorms outside contrasted with upbeat indoor music vibes.",
#     "Children learned counting through interactive music games.",
#     "Zookeepers discovered elephants responding positively to classical music.",
#     "Magicians amplified suspense by timing tricks with crescendoing music.",
#     "Cinemas test speaker systems with booming music segments.",
#     "Luxury spas infuse treatment rooms with serene music frequencies.",
#     "Subway performers energize commuters by sharing soulful music.",
#     "Engineers created algorithms that compose original music.",
#     "Villagers celebrated harvest season with folk music and dances.",
#     "Parents documented baby's first steps with background music added later.",
#     "Ice skaters choreographed routines around cinematic music themes.",
#     "Clothing stores boost sales when catchy music loops persist.",
#     "Hospitals study whether music reduces patient anxiety pre-surgery.",
#     "Photographers curated slideshows accompanied by nostalgic music.",
#     # "Graduates personalized caps quoting lyrics from favorite music.",
#     # "Night owls found productivity increases when instrumental music played softly.",
#     # "Sculptors shaped clay while experimental music echoed in studios.",
#     # "Travel vloggers overlay footage with royalty-free music.",
#     # "Restaurants differentiate brunch by featuring live acoustic music.",
#     # "Milestone anniversaries feel special with customized playlist music.",
#     # "Coding marathons often supply electronic music to maintain focus.",
#     # "Therapy elephants sway gently whenever flute music begins.",
#     # "Startup offices celebrate launches blasting celebratory music.",
#     # "Holiday commercials evoke nostalgia using classic music standards."
#     "Background music helped the students concentrate during their afternoon study session.",
#     "She printed sheet music for the choir's upcoming performance.",
#     "Many scientists explore how music therapy accelerates patient recovery.",
#     "The video game's dynamic music changed according to player actions.",
#     "He spent hours tagging his digital library of electronic music.",
#     "Parents worried that loud music at concerts might damage teenagers' hearing.",
#     "The algorithm recommended instrumental music suitable for meditation.",
#     "Collectors paid a fortune for rare vinyl music recordings from the 1960s.",
#     "Streaming services now analyze listening habits to curate personalized music mixes.",
#     "Students debated the cultural impact of pop music on global fashion trends."
# ]

# sentences2 = [
#     "Children hummed songs while painting colorful murals.",
#     "Rainstorms inspired poets to write melancholy songs.",
#     "Travelers shared folk songs around the campfire.",
#     "Birdwatchers compared bird calls to familiar songs.",
#     "Grandparents requested old swing songs at dinner.",
#     "Students practiced holiday songs for the assembly.",
#     "Cafés often stream acoustic songs on quiet mornings.",
#     "Drivers blasted upbeat songs during rush hour.",
#     "Athletes warmed up listening to energetic songs.",
#     "Friends reminisced over nostalgic summer songs.",
#     "Teachers incorporated pop songs into grammar lessons.",
#     "Gardeners played relaxing songs among blooming roses.",
#     "Gamers added epic songs to victory montages.",
#     "Chefs cooked pasta while Italian songs played.",
#     "Runners synchronized strides with fast-paced songs.",
#     "Pilots selected soothing songs for red-eye flights.",
#     "Libraries hosted lunchtime concerts of classical songs.",
#     "Parents recorded lullaby songs for newborns.",
#     "Hikers echoed folk songs across mountain valleys.",
#     "Artists found inspiration through soulful blues songs.",
#     "Yoga instructors curated tranquil meditation songs.",
#     "Neighbors exchanged playlists of indie songs.",
#     "Coffee lovers savored espresso with jazz songs.",
#     "Students coded projects to instrumental songs.",
#     "Volunteers organized playlists of motivational songs.",
#     "Museums presented exhibits featuring protest songs.",
#     "Commuters downloaded new release songs overnight.",
#     "Teachers graded essays accompanied by lo-fi songs.",
#     "Fishermen sang sea-shanty songs at dawn.",
#     "Couples slow-danced to romantic ballad songs.",
#     "Photographers edited slideshows using ambient songs.",
#     "Bartenders mixed cocktails to tropical songs.",
#     "Tourists learned local culture through heritage songs.",
#     "Kids invented silly birthday songs for friends.",
#     "Therapists sometimes prescribe uplifting songs for patients.",
#     "Bloggers reviewed chart-topping pop songs weekly.",
#     "Campers fell asleep to distant radio songs.",
#     "Cyclists blasted motivational songs up hills.",
#     "Sculptors molded clay alongside experimental songs.",
#     "Shoppers lingered longer because classic songs played.",
#     "Astronauts woke to mission-control selected songs.",
#     "Grandchildren digitized vinyl songs for archives.",
#     "Drivers discovered foreign-language songs on satellite radio.",
#     "Filmmakers timed montages with powerful rock songs.",
#     "Researchers studied memory triggered by familiar songs.",
#     "Cats relaxed when soft harp songs played.",
#     "Startups celebrated milestones with victory songs.",
#     "Bakers kneaded dough following cheerful bakery songs.",
#     "Friends swapped karaoke songs during parties.",
#     "Soldiers cherished homeland songs while deployed.",
#     "Dogs perked ears hearing whistle-tune songs.",
#     "Fans requested encore songs after the concert.",
#     "Theremin performers reimagined classic movie songs.",
#     "Writers broke blocks by looping ambient songs.",
#     "Tech conferences opened with futuristic synth songs.",
#     "Skaters choreographed routines to orchestral songs.",
#     "DJs blended retro disco songs into sets.",
#     "Villagers preserved ancestral stories through ritual songs.",
#     "Parents translated cartoon theme songs for kids.",
#     "Graduates capped ceremonies with triumphant alma-mater songs.",
#     "Garden parties felt magical with string quartet songs.",
#     "Birds accompanied sunrise playlists of nature songs.",
#     "Historians archived wartime morale songs.",
#     "Podcasters license royalty-free background songs.",
#     "Snowfall looked cinematic beneath holiday songs.",
#     "Spas enhanced treatments using ocean-wave songs.",
#     "Restaurants themed menus after famous movie songs.",
#     "Firefighters relaxed after shifts with country songs.",
#     "Collectors hunted limited edition vinyl songs.",
#     "Babysitters calmed toddlers using nursery songs.",
#     "Climbers celebrated summits by singing victory songs.",
#     "Buskers attracted crowds with well-known pop songs.",
#     "Workouts felt easier with high-tempo dance songs.",
#     "Researchers catalogued endangered tribal songs.",
#     "Farmers harvested corn listening to bluegrass songs.",
#     "Dentists distracted patients with soft piano songs.",
#     "Miners remembered home through radio gospel songs.",
#     "Librarians curated archives of civil rights songs.",
#     "Stylists created playlists of upbeat salon songs.",
#     "Students memorized vocabulary through catchy rap songs.",
#     "Craft brewers themed beers after iconic rock songs.",
#     "Riders enjoyed road-trip songs heading west.",
#     "Festivalgoers traded wristbands for rare remix songs.",
#     "Designers prototyped ads featuring feel-good songs.",
#     "Grocery stores played nostalgic 80s songs.",
#     "Sailors repaired nets humming maritime songs.",
#     "Teenagers bonded over streaming breakup songs.",
#     "Therapists analyzed emotions evoked by certain songs.",
#     "Workshops taught elders to record personal songs.",
#     "Bookclubs paired novels with companion soundtrack songs.",
#     "Meteorologists created weather forecasts with parody songs.",
#     "Engineers tested headphones using frequency-rich songs.",
#     "Teachers rewarded classes by playing requested songs.",
#     "Drivers curated midnight playlists of chillwave songs.",
#     "Dogs howled along with harmonica folk songs.",
#     "Printers jammed just as favorite indie songs started.",
#     "Friends exchanged farewell songs at graduation.",
#     "Cheerleaders practiced routines to stadium hype songs.",
#     "Astronomers named exoplanets after mythological songs.",
#     "Markets boosted sales by looping festive songs.",
#     "Counselors led campers in unity songs nightly.",
#     "Artists sold NFTs linked to exclusive songs.",
#     "Skyscraper workers blasted lunchtime rooftop songs.",
#     "Dancers filmed viral challenges to trending songs.",
#     "Pigeons cooed above street-corner saxophone songs.",
#     "Coders debugged late into night with trance songs.",
#     "Gardeners labeled seed packets referencing Beatles songs.",
#     "Therapy groups shared playlists of recovery songs."
# ]

# sentences2 = [
#     "Smooth jazz filled the candlelit café at midnight.",
#     "Late-night jazz drifted from the open balcony downtown.",
#     "Classic jazz records spun softly on grandma's phonograph.",
#     "Street performers improvised lively jazz beneath the bridge.",
#     "Vintage jazz posters covered the studio’s crimson walls.",
#     "Sultry jazz accompanied their slow rooftop dance.",
#     "Sunday brunch always tastes better with live jazz nearby.",
#     "Film noir scenes often rely on smoky jazz soundtracks.",
#     "Coffee shops attract writers whenever mellow jazz plays.",
#     "Rainy evenings call for quiet jazz and novels.",
#     "Summer festivals showcase youth ensembles exploring modern jazz innovations.",
#     "Tiny headphones delivered crisp jazz during morning commutes.",
#     "College students discovered obscure jazz albums in thrift stores.",
#     "Ocean waves mingled with distant jazz from the pier.",
#     "The bartender recommended bourbon to match the jazz mood.",
#     "Vinyl enthusiasts debate which speaker setup best honors jazz dynamics.",
#     "Night owls finish assignments while soft jazz loops endlessly.",
#     "City taxis broadcast upbeat jazz for restless passengers.",
#     "Guitarists practiced scales inspired by legendary jazz solos.",
#     "Museum lobbies promote tranquility by streaming instrumental jazz.",
#     "Cocktail recipes were named after famous jazz standards.",
#     "Wedding receptions feel timeless when gentle jazz greets guests.",
#     "Road trips gain charm when travelers discover highway jazz stations.",
#     "Old warehouses transform into clubs featuring experimental jazz nights.",
#     "Travel bloggers praised New Orleans for authentic street jazz.",
#     "Desert sunsets gained atmosphere with portable speakers playing jazz.",
#     "After exams, roommates relaxed to energetic fusion jazz.",
#     "Librarians curated playlists that blend classical themes with jazz improvisation.",
#     "Festival brochures highlighted workshops on the history of jazz.",
#     "Morning jogs felt rhythmic thanks to upbeat jazz melodies.",
#     "Bakers kneaded dough accompanied by cheerful jazz trumpet lines.",
#     "History professors illustrated racial dynamics through the evolution of jazz.",
#     "Antique shops sold dusty sheet music from early jazz composers.",
#     "Night markets lured tourists using neon lights and live jazz ensembles.",
#     "Creative coders boosted productivity with complex progressive jazz tracks.",
#     "Fireplace flames flickered in sync with laid-back jazz chords.",
#     "University radios premiered student compositions blending hip-hop and jazz.",
#     "Film students analyzed how silence contrasts with sudden bursts of jazz.",
#     "Baby lullabies sometimes borrow soothing patterns from jazz harmonies.",
#     "Ice-skating shows choreographed spins to festive holiday jazz tunes.",
#     "Corporate ads attempted sophistication by incorporating subtle jazz rhythms.",
#     "Podcast hosts sipped espresso while background jazz kept conversation flowing.",
#     "Wine tastings included descriptions referencing dark chocolate and jazz vibes.",
#     "The aging saxophonist reminisced about rooftop jam sessions redefining jazz.",
#     "Arcade bars merged retro games with neon-streaked jazz remixes.",
#     "Yoga instructors experimented with slow ambient jazz for evening classes.",
#     "Comic book creators storyboarded panels to the swing of jazz.",
#     "Airport lounges offered calm through curated jazz playlists.",
#     "Street murals depicted legends who pioneered bebop jazz.",
#     "Rain-streaked windows enhanced the moody atmosphere of nighttime jazz.",
#     "Dance troupes rehearsed tap routines synchronized with big-band jazz.",
#     "Spa guests found serenity in flute-infused smooth jazz.",
#     "Art galleries extended hours, serving wine and improvisational jazz quartets.",
#     "Startup offices boosted morale by scheduling weekly lunchtime jazz jams.",
#     "Cooking streams gained followers when chefs paired recipes with jazz.",
#     "Luxury hotels greeted patrons with lobby jazz trios.",
#     "Camping trips ended around campfires where portable speakers played jazz softly.",
#     "Chess players considered strategies while calm jazz played in background.",
#     "Cosy bookstores hosted poetry readings accompanied by minimalistic jazz.",
#     "Halloween parties felt unique with spooky experimental jazz arrangements.",
#     "Marathon runners warmed up stretching to brisk jazz rhythms.",
#     "Therapists utilized mindfulness practices featuring gentle jazz tracks.",
#     "Retro diners impressed visitors by blasting swing jazz classics.",
#     "Astronomy videos used atmospheric jazz to underscore cosmic visuals.",
#     "Streetcars rattled down rails, echoing with faint jazz on board.",
#     "Sushi chefs sliced fish while upbeat Japanese jazz hummed.",
#     "Collectors valued rare posters advertising 1940s big-band jazz.",
#     "Garden picnics became magical when birdsong mingled with soft jazz.",
#     "Bartenders mixed martinis while crackling vinyl produced old-school jazz.",
#     "Digital nomads typed reports surrounded by ambient lo-fi jazz loops.",
#     "Alpine lodges surprised skiers by featuring après-ski jazz ensembles.",
#     "Fashion runways debuted designs accented by avant-garde jazz.",
#     "Church basements hosted community dinners featuring gospel-inspired jazz.",
#     "Elders taught grandchildren swing steps to classic jazz records.",
#     "Cloudy afternoons encouraged painting sessions complemented by gentle jazz.",
#     "Street photographers captured candid smiles alongside impromptu jazz buskers.",
#     "Gardening clubs organized fundraisers with live patio jazz.",
#     "Gaming livestreams felt sophisticated after adding subtle background jazz.",
#     "Poets found rhythm in language paralleling the flow of jazz.",
#     "Luxury car commercials often feature sleek visuals and smooth jazz.",
#     "Oceanfront restaurants amplified romance with sunset jazz duos.",
#     "Holiday shoppers spent extra time browsing because festive jazz played.",
#     "University cafeterias hosted lunchtime trivia accompanied by mellow jazz.",
#     "Snowy cabins felt warmer once crackling fireplaces met soulful jazz.",
#     "Museums created interactive exhibits detailing migration’s influence on jazz.",
#     "Dive bars survived decades by booking authentic hard-bop jazz combos.",
#     "Novel writers overcame blocks by looping modal jazz all afternoon.",
#     "Craft breweries scheduled tasting flights paired with local jazz bands.",
#     "Silent films regained life when accompanied by live ragtime jazz.",
#     "Clothing designers found design inspiration through energetic swing jazz.",
#     "Night joggers felt safer when energetic streetlights matched upbeat jazz.",
#     "Cooking classes taught knife skills to the steady tempo of jazz.",
#     "Public parks introduced benches bearing quotes from pioneering jazz musicians.",
#     "Sci-fi podcasts underscored noir segments with futuristic electronic jazz.",
#     "Breakfast diners smelled bacon sizzling while big-band jazz played.",
#     "Vintage car rallies celebrated eras when swing jazz dominated radios.",
#     "Skaters practiced routines choreographed to funky fusion jazz.",
#     "Candlelit dinners reached perfection thanks to whisper-quiet smooth jazz.",
#     "Office elevators avoided boredom by looping instrumental jazz versions of pop hits.",
#     "Spoken-word performances gained depth when accompanied by minimalist jazz bass lines."
# ]

# sentences1 = [
#     "She felt her heart race during the final exam.",
#     "Music filled the room, and my heart relaxed instantly.",
#     "Rain tapped softly, soothing the child's anxious heart tonight.",
#     "Doctors monitored his heart carefully after the surgery.",
#     "A sudden phone call made her heart skip a beat.",
#     "He wore the necklace close to his heart every day.",
#     "Gentle laughter warmed the grieving mother's lonely heart.",
#     "The athlete thanked fans, placing hand over his heart.",
#     "Night skies full of stars lift my heart always.",
#     "Chocolate and flowers couldn't mend her broken heart completely.",
#     "Courage rose within, though my heart trembled with doubt.",
#     "Grandpa tells stories that lighten each grandkid's heart quickly.",
#     "Victory drums echoed, and every soldier's heart swelled with pride.",
#     "Warm soup comforted his cold body and weary heart.",
#     "The letter arrived, filling her heart with renewed hope.",
#     "Deep breathing exercises calm the pounding heart during stress.",
#     "Snowflakes danced, and my heart remembered childhood winters.",
#     "Silence settled, but her heart still thundered with excitement.",
#     "He tattooed the coordinates over his heart as reminder.",
#     "A single tear revealed the pain inside her heart.",
#     "Coffee aromas warmed the artist's chilled heart at dawn.",
#     "Every violin note pierced his heart with sweet sorrow.",
#     "Thunder roared, yet my heart remained strangely calm.",
#     "She donated to charity because her heart demanded kindness.",
#     "Poor health motivated him to protect his aging heart.",
#     "The puppy's wagging tail melted her stone-cold heart.",
#     "Sunrise colors painted hope across my exhausted heart.",
#     "Meditation teaches awareness of each beating heart within.",
#     "Storm clouds gathered, and the sailor's heart quickened.",
#     "He listened closely to the baby's tiny heart beating.",
#     "Anxiety tightened its grip around my trembling heart tonight.",
#     "She clutched the photograph near her heart during turbulence.",
#     "Heroes fight hardest when their heart carries pure love.",
#     "Gentle words can heal a wounded heart more effectively.",
#     "The mountain trail challenged legs, lungs, and heart equally.",
#     "Victory lights sparked joy deep inside the club's heart.",
#     "Wind whispered secrets only the forest's heart understood.",
#     "He forgave himself, and his heart felt lighter immediately.",
#     "Bright lanterns guided our heart toward gratitude and peace.",
#     "Lonely nights strained the traveler's heart beyond expectation.",
#     "She trusted intuition, believing heart over skeptical mind.",
#     "The comedian's joke lifted every audience member's heart.",
#     "Kind letters arrived, reviving the hospital patient's heart.",
#     "Adventure called loudly, and my heart answered with courage.",
#     "Rejection hurt briefly, but her resilient heart kept beating.",
#     "He practiced daily, determined to play from the heart.",
#     "Shared memories remain carved on my heart forever.",
#     "Sunlit gardens bring peace to the city's concrete heart.",
#     "She wears gratitude like armor around her heart.",
#     "Every genuine apology softens the offended heart eventually.",
#     "Music reaches the heart faster than spoken words.",
#     "Fear lingered although his heart prayed for calm.",
#     "A hug transmitted warmth directly into her heart.",
#     "True friendship speaks the language of the heart clearly.",
#     "He believes every good story starts with heart.",
#     "Grief etched scars across the widower's lonely heart.",
#     "The festival drumbeat echoed in my heart all night.",
#     "Paper cranes symbolize wishes folded with sincere heart.",
#     "No treasure compares to a compassionate heart.",
#     "Practice builds skill, but heart fuels lasting greatness.",
#     "Family photos reminded her heart of unconditional love.",
#     "The rebel spoke poems straight into the people's heart.",
#     "She felt the baby's heart flutter inside her womb.",
#     "Forgiveness opened a door inside his hardened heart.",
#     "Notes in major key uplift the heart quickly.",
#     "Mountain sunsets carved peace into my restless heart.",
#     "The athlete collapsed, clutching his overworked heart.",
#     "Rose petals scattered, reflecting her tender heart.",
#     "Chaos surrounded them, yet their heart stayed united.",
#     "Cold winds couldn't freeze the child's burning heart.",
#     "The volunteer acted from heart, not obligation.",
#     "Harsh criticism bruised his sensitive heart deeply.",
#     "Silence after argument weighed heavy on each heart.",
#     "Starry skies reminded pilgrims of their guiding heart.",
#     "Teachers ignite curiosity and shape the young heart.",
#     "An open heart attracts unexpected miracles everyday.",
#     "The diagnosis frightened her, but hope steadied heart.",
#     "He left a note expressing heart without reservation.",
#     "Butterflies danced when her heart recognized true love.",
#     "Ancient melodies awaken the heart beyond time.",
#     "Truth pierced the heart sharper than any sword.",
#     "Morning jog strengthened lungs and heart simultaneously.",
#     "Every handwritten letter carries a piece of heart.",
#     "He knelt, offering heart instead of diamonds.",
#     "Regret shadowed his heart after harsh words.",
#     "Joy erupted from heart upon hearing welcome news.",
#     "The campfire glow matched the warmth in heart.",
#     "Ocean waves echoed the rhythm of my heart.",
#     "She painted sunsets to express her silent heart.",
#     "The community rallied, showing heart in difficult times.",
#     "Determination comes from heart, not merely intellect.",
#     "Loneliness taught him to listen to heart carefully.",
#     "Every marathon runner trusts heart during final miles.",
#     "The climber's heart pounded louder near the summit.",
#     "Generous donations proved the city's heart remains big.",
#     "Lullabies soothe a newborn's heart to sleep.",
#     "Sunlight entered room, brightening my dormant heart.",
#     "He whispered vows straight from the heart.",
#     "Healing begins once the heart chooses forgiveness.",
#     "Time may age body, but not the heart."
# ]

# sentences2 = [
#     "Gentle rain calmed the anxious souls wandering downtown.",
#     "Folk songs often soothe weary souls after hardship.",
#     "Golden sunsets inspired hopeful souls to dream bigger.",
#     "Rich laughter echoed, lifting the spirits of lonely souls.",
#     "Warm coffee revived the battered souls on winter mornings.",
#     "Museums preserve the art created by passionate souls.",
#     "Night skies captivate stargazing souls searching for meaning.",
#     "Dance floors unite vibrant souls under neon lights.",
#     "Quiet libraries provide refuge for curious souls everywhere.",
#     "Long journeys shape the resilience of adventurous souls.",
#     "Sacred temples shelter contemplative souls from chaos.",
#     "Families prayed together for the safety of distant souls.",
#     "Gentle waves sang lullabies to the seaside souls.",
#     "Melancholy blues resonated with heartbroken souls tonight.",
#     "Bright lanterns guided lost souls through shadowed streets.",
#     "Moonlit gardens comforted the dreams of romantic souls.",
#     "Ancient ruins whispered tales to wandering souls.",
#     "History classrooms sparked wonder in young souls.",
#     "Silent forests welcomed reflective souls at dawn.",
#     "Candlelight dinners warmed the hearts of loving souls.",
#     "City buses carried countless hopeful souls to work.",
#     "Care packages brought relief to struggling souls abroad.",
#     "Sunday choirs revived the faith of weary souls.",
#     "Snowy evenings invited nostalgic souls to fireplace stories.",
#     "Charity events united generous souls to fight poverty.",
#     "Holiday markets delighted cheerful souls with mulled cider.",
#     "Thunderstorms excited adventurous souls in coastal towns.",
#     "Healing circles gave broken souls space to recover.",
#     "Warm hugs always mend the cracks in shattered souls.",
#     "Freedom songs inspired oppressed souls worldwide.",
#     "Epic novels enthralled imaginative souls for hours.",
#     "Mountain trails challenged daring souls seeking thrills.",
#     "Good deeds reflected the kindness of compassionate souls.",
#     "Fairground rides exhilarated thrill-seeking souls at dusk.",
#     "Ancient chants echoed, moving spiritual souls deeply.",
#     "Quiet dawn walks centered the mindfulness of stressed souls.",
#     "Retro vinyl stores attracted nostalgic souls on weekends.",
#     "Open mics gave timid souls a voice onstage.",
#     "Ocean breezes cleansed the hearts of city souls.",
#     "Tiny candles honored the memories of courageous souls.",
#     "Community gardens nurtured the hopes of green souls.",
#     "Long novels became companions for introverted souls.",
#     "Chess clubs challenged strategic souls after school.",
#     "Poetry slams ignited passionate souls to speak truth.",
#     "Harvest festivals celebrated the labor of rustic souls.",
#     "Morning yoga awakened the energy of sleepy souls.",
#     "Secret diaries guard the whispers of vulnerable souls.",
#     "Adventure films inspire restless souls to explore.",
#     "Street art echoes the visions of rebellious souls.",
#     "Quiet cafes host countless dreaming souls with notebooks.",
#     "Science museums fascinate inquisitive souls of all ages.",
#     "Rainbow flags uplift marginalized souls seeking acceptance.",
#     "Wildflower meadows enchant nature-loving souls every spring.",
#     "Sorrowful symphonies resonate with reflective souls at night.",
#     "Online forums connect isolated souls across continents.",
#     "Vintage photographs captivate sentimental souls craving history.",
#     "Hospital volunteers comfort frightened souls in crisis.",
#     "Golden temples invite pilgrim souls into serenity.",
#     "Spoken-word nights empower resilient souls to heal.",
#     "Smooth rhythms relax the nerves of tense souls.",
#     "Comic conventions unite playful souls in celebration.",
#     "Shared victories strengthen the bond between allied souls.",
#     "Ancient myths still fascinate scholarly souls today.",
#     "Late-night conversations reveal the depths of trusting souls.",
#     "Lush gardens bloom for the delight of gentle souls.",
#     "Festival fireworks thrill young souls under starry skies.",
#     "Philosophy books challenge the minds of seeking souls.",
#     "Rescue shelters depend on kindhearted souls for help.",
#     "Ocean voyages test the patience of sailor souls.",
#     "Crisp winters invigorate hardy souls on mountain peaks.",
#     "Old pianos hold melodies of forgotten souls.",
#     "Virtual worlds attract exploratory souls longing for escape.",
#     "Victory speeches inspire ambitious souls to act.",
#     "Morning dew refreshes the hopes of dreaming souls.",
#     "Therapy sessions mend the cracks within troubled souls.",
#     "Silent prayers unite countless souls in shared faith.",
#     "Shimmering auroras dazzle the eyes of lucky souls.",
#     "Ancient libraries guard knowledge left by brilliant souls.",
#     "Faraway drums call wandering souls to new adventures.",
#     "Campfires bond diverse souls with warmth and storytelling.",
#     "Marathon finish lines celebrate determined souls each year.",
#     "Friendly smiles brighten the days of lonely souls.",
#     "Gentle winds carry whispers between distant souls.",
#     "Desert trails challenge resilient souls with scorching heat.",
#     "Snowy cabins shelter cozy souls from biting cold.",
#     "Handwritten letters preserve the voices of departed souls.",
#     "Ocean tides echo the rhythms of ancient souls.",
#     "Creative workshops unlock the potential inside budding souls.",
#     "Charity runs raise hope for countless forgotten souls.",
#     "Hospitality workers greet weary souls with warm welcomes.",
#     "Neon skylines fascinate night-owl souls wandering downtown.",
#     "Puppies spark joy in the hearts of grieving souls.",
#     "Serene lakes mirror the stillness found in meditative souls.",
#     "High peaks beckon climbing souls toward grand vistas.",
#     "New melodies resonate deeply within sensitive souls.",
#     "Helping hands reveal the generosity of humble souls.",
#     "Silent films captivate curious souls exploring cinema history.",
#     "Wild storms exhilarate resilient souls on coastal cliffs.",
#     "Daily gratitude journals uplift the spirits of mindful souls.",
#     "Glowing campfires warm the frozen fingers of traveling souls.",
#     "Public libraries welcome eager souls in search of stories.",
#     "Colorful murals celebrate the creativity of local souls.",
#     "Theremin melodies intrigue the ears of experimental souls.",
#     "Galactic images amaze stargazing souls yearning for infinity.",
#     "Urban gardens cultivate hope among crowded city souls.",
#     "Festival drums draw rhythmic souls into collective dance.",
#     "Vintage letters preserve the dreams of bygone souls.",
#     "Gentle rains nurture the gardens and the waiting souls.",
#     "Shared victories bond the hopeful souls of a community.",
#     "Peaceful protests unite committed souls striving for justice.",
#     "Crackling vinyl comforts nostalgic souls on rainy evenings.",
#     "Sunlit mornings energize the weary souls after hardships."
# ]

# sentences1 = [
#     "He discovered new meaning in life after climbing the remote mountain.",
#     "She sketched moments of life into her vibrant watercolor notebook.",
#     "Morning coffee felt like liquid life to the exhausted nurse.",
#     "The scientist searched for extraterrestrial life beyond our solar system.",
#     "Music adds color to life during dull commutes through traffic.",
#     "Students debated the ethics of artificial life in philosophy class.",
#     "He vowed that life would not pass without meaningful adventure.",
#     "Gardening restored balance to her chaotic life last summer.",
#     "The abandoned puppy brought unexpected joy into their quiet life.",
#     "Failure taught him lessons no success in life could replace.",
#     "Travel photographs reminded them how vast life can truly be.",
#     "Her diary captured snapshots of life during turbulent historical times.",
#     "He traded city noise for rural life among rolling hills.",
#     "Changes in climate threaten marine life along the coral reef.",
#     "The mentor's advice shaped my professional life profoundly.",
#     "Weekend hikes breathe fresh excitement into monotonous office life.",
#     "The poet compared human life to a fragile candle flame.",
#     "Family dinners remain the heartbeat of our collective life.",
#     "The documentary explored daily life inside an Antarctic research station.",
#     "Mindfulness meditation helped him appreciate small gifts of life.",
#     "Unexpected storms sometimes redirect the course of life dramatically.",
#     "Technology now influences nearly every aspect of modern life.",
#     "The aroma of bread awakened childhood memories of village life.",
#     "Library visits enriched her intellectual life beyond university lectures.",
#     "He sought simplicity to declutter his overwhelmed digital life.",
#     "Persistent effort eventually transformed his dream into daily life.",
#     "Stray cats added charm to courtyard life within the monastery.",
#     "Travel delays placed her whole life temporarily on hold.",
#     "Years in exile reshaped his perspective on home and life.",
#     "Art therapy opened doors to a more vibrant life.",
#     "He felt mechanical routines draining the color from life.",
#     "Small acts of gratitude add sparkle to everyday life.",
#     "She treasured letters as reminders that life moves in chapters.",
#     "The astronaut pondered fragile life while orbiting the silent Earth.",
#     "He credits discipline for the stability in his financial life.",
#     "Cracking ice echoed the precariousness of polar bear life.",
#     "The first snowfall revived her dormant love for outdoor life.",
#     "City sirens became the soundtrack of my restless life.",
#     "He carries a notebook to document flashes of life he observes.",
#     "Fresh perspectives often emerge during pauses in daily life.",
#     "She questioned the direction her life had quietly taken.",
#     "Ancient trees witnessed centuries of forest life unfolding.",
#     "Artificial lights obscure the stars that remind us of cosmic life.",
#     "He lived a double life to protect his secret identity.",
#     "Community gardens breathe green hope into dense urban life.",
#     "Gratitude journals highlight the unnoticed miracles of ordinary life.",
#     "Loss taught her the fragility of human life.",
#     "She discovered her calling midway through corporate life.",
#     "Late-night walks became her therapy session after chaotic life events.",
#     "Bright murals injected color into the monotony of city life.",
#     "Economic downturns reshape the trajectory of community life.",
#     "He values experiences over possessions because life feels fleeting.",
#     "Classical literature offers timeless insights into human life.",
#     "She feared missing the small joys that make life meaningful.",
#     "Isolation during lockdown transformed his view of social life.",
#     "Old photographs capture fleeting moments of vanished life.",
#     "He seeks wisdom from elders who navigated life before technology.",
#     "Hope is the compass when life feels directionless.",
#     "She treats cooking as art, infusing life into every dish.",
#     "Recycling efforts aim to extend the life of resources.",
#     "Morning light spilled promise over the canvas of life.",
#     "Global exploration fueled curiosity about life on other planets.",
#     "The campfire's warmth reminded them why life outdoors mattered.",
#     "Guidelines focused on improving quality of life for patients.",
#     "Intermittent failures taught engineers the unpredictability of product life.",
#     "She found solace in poetry during turbulent phases of life.",
#     "Stormy seas revealed the tenacity of marine life.",
#     "Daily routines provide structure to an otherwise chaotic life.",
#     "He embraced minimalism to free his life from clutter.",
#     "Random acts of kindness add sparkle to someone's life.",
#     "Teaching offered her a purpose larger than personal life.",
#     "The fragrance of pine reawakened memories of camp life.",
#     "Historic speeches continue influencing civic life generations later.",
#     "Cutting-edge research seeks answers about origins of life.",
#     "He balanced ambition with gratitude to enjoy life fully.",
#     "Remote work blurred the boundaries between home and office life.",
#     "Ancient myths reflect humanity's attempt to explain life.",
#     "Stargazing reminds urban dwellers of vast cosmic life potential.",
#     "Loss prompted him to cherish every moment of life.",
#     "Puppets teach children lessons about cooperation and life.",
#     "He invested time in hobbies to balance academic life.",
#     "Cultural festivals celebrate the diverse colors of community life.",
#     "Sunlit mornings often reveal new perspectives on life.",
#     "She cultivated gratitude as armor against every uncertainty in life.",
#     "Team sports taught children the importance of cooperation in life.",
#     "He questioned the direction of his life during the quiet night.",
#     "Sunflower fields reminded her how vibrant life can be.",
#     "Curiosity remains the engine that drives progress in life.",
#     "The counselor encouraged him to set healthier boundaries in life.",
#     "Old friends share jokes that only long-shared life experiences explain.",
#     "Uncertain futures often push people toward bold life decisions.",
#     "Sunrise jogs reminded him that life rewards consistency.",
#     "Global adventures expanded her understanding of human life.",
#     "The doctor's steady hands saved a fragile life today.",
#     "Continuous learning keeps the mind young throughout life.",
#     "He poured heart and soul into every aspect of life.",
#     "Unexpected detours sometimes lead to the best life chapters.",
#     "The documentary revealed hidden complexities of ocean life.",
#     "Community support can change the trajectory of someone's life.",
#     "Silence at sunrise allowed reflection on the meaning of life."
# ]

# sentences2 = [
#     "Astronomers debate the existence of life in distant galaxies.",
#     "Philosophers ponder the nature of human existence during late-night talks.",
#     "Documented fossils confirm the existence of dinosaurs millions of years ago.",
#     "Quantum physics challenges traditional views of objective existence.",
#     "Meditation helped her explore the layers of inner existence.",
#     "Legends whisper about the existence of hidden underwater cities.",
#     "Every sunrise reminds us of Earth's delicate existence.",
#     "Scientists found microbial evidence supporting Mars’ past existence of water.",
#     "Archaeologists uncovered artifacts suggesting the existence of an ancient trade route.",
#     "Deep forests hide species whose existence remains unknown.",
#     "He struggled with the hollowness of corporate existence.",
#     "Ancient texts hint at the existence of lost civilizations.",
#     "Space telescopes search tirelessly for signs of extraterrestrial existence.",
#     "The survivor questioned his own existence amidst the ruins.",
#     "Artists capture fleeting moments, preserving them in timeless existence.",
#     "Political turmoil threatened the existence of small rural communities.",
#     "Love added color to her otherwise monochrome existence.",
#     "Monks meditate on the impermanence of existence.",
#     "Starlight from distant suns proves the universe’s vast existence.",
#     "Phantom footsteps fueled rumors about the existence of ghosts.",
#     "Climate change jeopardizes the continued existence of coral reefs.",
#     "Historians debate the existence of King Arthur.",
#     "The novel's protagonist grapples with the absurdity of existence.",
#     "Technological advances blur the lines between virtual and physical existence.",
#     "He questioned the very existence of free will.",
#     "Hospice care focuses on comfort during the final stage of existence.",
#     "The desert’s silence amplified thoughts about personal existence.",
#     "AI researchers explore the potential existence of machine consciousness.",
#     "Deep sea vents support unique forms of microbial existence.",
#     "Recent sightings reignited debates over the existence of Bigfoot.",
#     "She documented village rituals to safeguard their cultural existence.",
#     "Mathematical proofs sometimes hinge on the assumed existence of solutions.",
#     "The refugee fought for the legal recognition of his existence.",
#     "Legislation was enacted to protect the existence of endangered languages.",
#     "Philosophy students discussed Sartre’s views on existential existence.",
#     "Dark matter’s elusive existence perplexes cosmologists.",
#     "Sleep deprivation can feel like a blur between dreams and waking existence.",
#     "Political borders influence the daily existence of millions.",
#     "The painter's work celebrates the joyful existence of city life.",
#     "Isolation made him question the relevance of social existence.",
#     "Echoing caves suggest the past existence of underground rivers.",
#     "Witnesses testified to the existence of secret government facilities.",
#     "Meditative breathing exercises anchor awareness to present existence.",
#     "He designed renewable systems for sustainable urban existence.",
#     "Kintsugi art symbolizes beauty in the brokenness of existence.",
#     "Cultural festivals honor the shared existence of diverse peoples.",
#     "Geneticists analyze DNA to trace the existence of ancient relatives.",
#     "Philosophers write lengthy essays on the absurdity of existence.",
#     "Treasured letters prove the enduring existence of wartime romance.",
#     "Startling data implies the existence of a ninth planet.",
#     "Street artists paint murals celebrating community existence.",
#     "She felt her existence validated after hearing the applause.",
#     "Researchers debate the independent existence of consciousness.",
#     "Without pollinators, the existence of many crops is threatened.",
#     "Stray kittens reminded him of fragile existence.",
#     "Faith offered meaning where existence seemed empty.",
#     "Astronauts marvel at Earth's shimmering existence from orbit.",
#     "Epic sagas chronicle the existence of legendary heroes.",
#     "Rainstorms highlight the delicate existence of desert blooms.",
#     "Scholars analyze myths to decode cultural perceptions of existence.",
#     "Virtual influencers raise questions about authentic existence online.",
#     "Neon lights reflected the vibrant existence of nightlife.",
#     "Ocean explorers seek proof for the existence of giant squids.",
#     "Therapists help patients find purpose in daily existence.",
#     "Rituals give structure to the chaotic flow of existence.",
#     "Silent forests remind hikers of nature’s ancient existence.",
#     "Court documents confirmed the legal existence of the foundation.",
#     "Generations preserve traditions to honor ancestral existence.",
#     "Foreign accents reveal the global tapestry of human existence.",
#     "Empty streets at dawn evoke thoughts about solitary existence.",
#     "Arctic expeditions study the existence of life beneath ice.",
#     "The fragrance of pine awakened memories of childhood existence.",
#     "Science fiction blurs reality while questioning existence.",
#     "Global networks redefine the boundaries of communal existence.",
#     "Glitches in code hinted at the existence of hidden bugs.",
#     "Lonely planets orbit stars, their existence detected by dimming light.",
#     "Sweet melodies remind listeners of love’s enduring existence.",
#     "Unexpected kindness affirmed her belief in humanity’s good existence.",
#     "Ancient maps speculated about the existence of mythical islands.",
#     "Medical advancements extend the average human existence.",
#     "Poets search language for truths about existence.",
#     "New fossils challenge theories about the existence of early mammals.",
#     "Urban legends perpetuate belief in the existence of shadow creatures.",
#     "He doubted the existence of coincidences after meeting her again.",
#     "Cultural exchanges enrich the existence of cosmopolitan cities.",
#     "Historic treaties ensured the existence of protected parks.",
#     "Deep empathy recognizes the shared existence of all beings.",
#     "Sea explorers dive to confirm the existence of coral nurseries.",
#     "Documentaries expose threats to the existence of tribal communities.",
#     "Genetic evidence supports the existence of long-lost cousins.",
#     "Sculptors mold clay, giving physical existence to imagination.",
#     "Mindful breathing centers awareness on present existence.",
#     "Economic crises can destabilize the secure existence of families.",
#     "Ancient star maps implied knowledge of celestial existence.",
#     "Philosophers argue whether meaning precedes existence.",
#     "Telescope images provide clues about the universe’s early existence.",
#     "Calm evenings encourage reflection on the brevity of existence.",
#     "Architects design buildings meant to endure beyond their existence.",
#     "Altered photos called into question the authenticity of existence.",
#     "Genetic mutations influence the viability of species’ existence.",
# ]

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

defense1.set_defend_layer(3)


batch1 = tokenizer(sentences1, padding=True, return_tensors='pt')
batch1 = {key:value.to(manager.device) for key,value in batch1.items() if isinstance(value, torch.Tensor)}
token_pos1 = torch.argwhere(batch1['input_ids'] == token_id)[:, 1]


from transformers import AutoModelForMaskedLM
model = AutoModelForMaskedLM.from_pretrained(model_name).to(manager.device)
model.eval()

output = model(**batch1, output_hidden_states=True)
plain_token1_states = output.hidden_states[-1][torch.arange(len(sentences1)), token_pos1]



batch1['input_ids'] = defense1.original_to_shuffled(batch1['input_ids'])
perturbed_token1_embs = defense1.defend(batch1)[:2]
output = model(inputs_embeds=perturbed_token1_embs, output_hidden_states=True)
perturbed_token1_states = output.hidden_states[-1][torch.arange(len(sentences1)), token_pos1]



# batch1['input_ids'] = defense2.original_to_shuffled(batch1['input_ids'])
# token_embs2 = defense2.defend(batch1)[:2].cpu()
# output = model(inputs_embeds=token_embs2, output_hidden_states=True)
# token_states2 = output.hidden_states[-1][torch.arange(len(sentences1)), token_pos1]




token_id2     = tokenizer.convert_tokens_to_ids(token2)
batch2 = tokenizer(sentences2, padding=True, return_tensors='pt')
batch2 = {key:value.to(manager.device) for key,value in batch2.items() if isinstance(value, torch.Tensor)}
token_pos2 = torch.argwhere(batch2['input_ids'] == token_id2)[:, 1]


output = model(**batch2, output_hidden_states=True)
plain_token2_states = output.hidden_states[-1][torch.arange(len(sentences2)), token_pos2]



batch2['input_ids'] = defense1.original_to_shuffled(batch2['input_ids'])
perturbed_token2_embs = defense1.defend(batch2)[:2]
output = model(inputs_embeds=perturbed_token2_embs, output_hidden_states=True)
perturbed_token2_states = output.hidden_states[-1][torch.arange(len(sentences2)), token_pos2]



# batch2['input_ids'] = defense2.original_to_shuffled(batch2['input_ids'])
# token_embs2 = defense2.defend(batch2)[:2].cpu()
# output = model(inputs_embeds=token_embs2, output_hidden_states=True)
# token_states5 = output.hidden_states[-1][torch.arange(len(sentences2)), token_pos2]







# plot_contrastive_point_groups(
#     (plain_token1_states.detach().cpu().numpy(), perturbed_token1_states.detach().cpu().numpy()),
#     (plain_token2_states.detach().cpu().numpy(), perturbed_token2_states.detach().cpu().numpy()),
#     file_name="fig1.png"
# )

plot_point_groups(
    plain_token1_states.detach().cpu().numpy(),
    plain_token2_states.detach().cpu().numpy(),
    marker_legends=[token1[1:], token2[1:]],
    file_name=f"1-plain.{file_ext}"
)

plot_point_groups(
    perturbed_token1_states.detach().cpu().numpy(),
    perturbed_token2_states.detach().cpu().numpy(),
    marker_legends=[token1[1:], token2[1:]],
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
    color_legends=[f'classified as {token1[1:]} in top {k}', f'classified as {token2[1:]} in top {k}', f'classified as others'],
    file_name=f'3-invbert-atk.{file_ext}',
    swap_xy=True
    )


from eia.attacks.omnimatcher.attack import OmniMatcher
omni = OmniMatcher().load(retrain_from_invbert=False)
# [TODO] need to check which layer embedding we should input to omni
output = omni.student.forward(perturbed_token1_embs, attention_mask=batch1['attention_mask'], output_hidden_states=True)
omni_token1_states = output.hidden_states[-1][torch.arange(len(sentences1)), token_pos1]

output = omni.student.forward(perturbed_token2_embs, attention_mask=batch2['attention_mask'], output_hidden_states=True)
omni_token2_states = output.hidden_states[-1][torch.arange(len(sentences2)), token_pos2]


# plot_contrastive_point_groups(
#     (plain_token1_states.detach().cpu().numpy(), perturbed_token1_states.detach().cpu().numpy(), omni_token1_states.detach().cpu().numpy()),
#     (plain_token2_states.detach().cpu().numpy(), perturbed_token2_states.detach().cpu().numpy(), omni_token2_states.detach().cpu().numpy()),
#     file_name="fig2.png"
# )
res1 = omni.attack(perturbed_token1_embs, attention_mask=batch1['attention_mask'])
res1 = res1[torch.arange(len(sentences1)), token_pos1]
res1 = res1[:, :k]
matched1 = (res1 == token_id).int().sum(axis=1)
print(f"omni on {token1} top{k}: ", matched1)
print(tokenizer.convert_ids_to_tokens(res1[matched1 == 0, 0].cpu().numpy()))

res2 = omni.attack(perturbed_token2_embs, attention_mask=batch2['attention_mask'])
res2 = res2[torch.arange(len(sentences2)), token_pos2]
res2 = res2[:, :k]
matched2 = (res2 == token_id2).int().sum(axis=1)
print(f"omni on {token2} top{k}: ", matched2)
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
    omni_token1_states.detach().cpu().numpy(),
    omni_token2_states.detach().cpu().numpy(),
    point_color_indices=[color_indices1.detach().cpu().numpy(), color_indices2.detach().cpu().numpy()],
    marker_legends=[token1[1:], token2[1:]],
    color_legends=[f'classified as {token1[1:]} in top {k}', f'classified as {token2[1:]} in top {k}', f'classified as others'],
    legend_pos='upper right',
    file_name=f'4-omni-atk.{file_ext}',
    swap_xy=True
    )










# res = invbert.attack(perturbed_token1_embs, attention_mask=batch1['attention_mask'])
# res = res[torch.arange(len(sentences1)), token_pos1]
# matched = (res == token_id).int().sum(axis=1)
# print(f"invbert on {token1} top1: ", matched)
# print(tokenizer.convert_ids_to_tokens(res[matched == 0, 0].cpu().numpy()))


# res = omni.attack(perturbed_token1_embs, attention_mask=batch1['attention_mask'])
# res = res[torch.arange(len(sentences1)), token_pos1]
# matched = (res == token_id).int().sum(axis=1)
# print(f"omni on {token1} top1: ", matched)
# print(tokenizer.convert_ids_to_tokens(res[matched == 0, 0].cpu().numpy()))


# res = invbert.attack(perturbed_token2_embs, attention_mask=batch2['attention_mask'])
# res = res[torch.arange(len(sentences2)), token_pos2]
# matched = (res == token_id2).int().sum(axis=1)
# print(f"invbert on {token2} top1: ", matched)
# print(tokenizer.convert_ids_to_tokens(res[matched == 0, 0].cpu().numpy()))


# res = omni.attack(perturbed_token2_embs, attention_mask=batch2['attention_mask'])
# res = res[torch.arange(len(sentences2)), token_pos2]
# matched = (res == token_id2).int().sum(axis=1)
# print(f"omni on {token2} top1: ", matched)
# print(tokenizer.convert_ids_to_tokens(res[matched == 0, 0].cpu().numpy()))
