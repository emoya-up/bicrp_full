import numpy as np
from matplotlib import pyplot as plt, cm
import random

colors = cm.viridis(np.linspace(0.1, 0.6, 2))
    
fig, ax = plt.subplots(figsize=(5,3.8))
for x in range(16):
    rando = random.randint(0, 376)
    if x == 0:
        file_random = np.load(f"results/faithfulness/vggfaceepoch_2_loss_0.41_tri_features.conv_5_3_random_{rando}.npz")
        ax.plot(file_random['curves'], color=colors[1], label="random order")
        file_bicrp = np.load(f"results/faithfulness/vggfaceepoch_2_loss_0.41_tri_features.conv_5_3_{rando}.npz")
        ax.plot(file_bicrp['curves'], color=colors[0], label="BiCRP order")
    else:
        file_random = np.load(f"results/faithfulness/vggfaceepoch_2_loss_0.41_tri_features.conv_5_3_random_{rando}.npz")
        ax.plot(file_random['curves'], color=colors[1])
        file_bicrp = np.load(f"results/faithfulness/vggfaceepoch_2_loss_0.41_tri_features.conv_5_3_{rando}.npz")
        ax.plot(file_bicrp['curves'], color=colors[0])
    

ax.set_xlim(0, 50)
ax.set_xlabel("flipped channels (%)")
ax.set_ylabel("cosine similarity")
ax.grid(alpha=0.3)
ax.legend()

fig.savefig("results/explain_std.png", dpi=200)