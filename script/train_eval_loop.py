#####
# BASE CODE IS FROM ZENNIT SOURCE AND PYTORCH TUTORIALS
# github.com/chr5tphr/zennit
# docs.pytorch.org/tutorials/beginner/introyt/trainingyt.html
####

import os
import numpy as np
import matplotlib.pyplot as plt

from argparse import ArgumentParser
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.metrics.pairwise import cosine_similarity
from seaborn import heatmap
from PIL import Image
from torch import nn
from torch import Generator, Tensor, optim, cuda, float as tfloat, ones, save as tsave, load as tload, permute as tpermute
from torch.utils.data import ConcatDataset, DataLoader, random_split
from torchvision.models import vgg11 #, resnet18, vgg11_bn
from torchvision.models import VGG11_Weights #, VGG11_BN_Weights, ResNet18_Weights
from tqdm import tqdm

# internal imports
from script.data_operations.dataset import BiometricsDataset, MIDVDataset, transform, transform_img, inverse_norm
from models.VGGFace import VGGFace


# WORKFLOW SETUP #
parser = ArgumentParser(prog='biometricsModel',
                        description='Initializes and trains pre-trained or dummy models on ID data',
                        epilog='Implement whatever you are missing')

# the registered arguments modify the workflow or output
parser.add_argument('-s', '--stream_interval', action='store', type=int)

parser.add_argument('-d', '--display', action='store_true')
parser.add_argument('-e', '--evaluate', action='store_true')
parser.add_argument('-t', '--train-new', action='store_true')
parser.add_argument('-v', '--verbose', action='store_true')

args = parser.parse_args()  # parse arguments

if cuda.is_available():
    device = "cuda"
else:
    device = "cpu"
print(f"using device: {device}")

# MODEL DEFINITION #
if device == 'cuda' and args.train_new:
    weights = tload('checkpoints/vggface_0_default_0_.pth')
    start_epoch = 0
elif device != 'cuda' and args.train_new:
    weights = VGG11_Weights.DEFAULT     # train with VGG11 default
    start_epoch = 0
else:
    checkpoints = os.listdir('checkpoints') # get checkpoint with max Average Cosine Similarity
    min_loss_mod = min(checkpoints, key=lambda x: float(x.split('_')[3][:6]))
    print(f'Loading weights with minimum loss of: {min_loss_mod}')
    weights = tload(f'checkpoints/{min_loss_mod}', weights_only=True)
    start_epoch = int(min_loss_mod.split('_')[1]) + 1

model = VGGFace()
# model = VGGFace()
model.load_state_dict(weights)
for i, layer in enumerate(model.features):
    # for param in layer.parameters():
    #     param.requires_grad = False
    for param in model.features[layer].parameters():
        param.requires_grad = False
    if i > 15:
        break

model.to(device)

loss_fn = nn.TripletMarginWithDistanceLoss(
    distance_function=lambda x, y: 1 - nn.functional.cosine_similarity(x, y)
)
# loss_fn = nn.CosineEmbeddingLoss()
optimizer = optim.Adam(model.parameters(), lr=3e-5) #1e-6

# TRAINING AND EVALUATION #
def run_one_epoch(train_dataset, val_dataset, epoch_index):
    '''
    runs a training loop, then an evaluation loop if not otherwise specified
    args:
        train_dataset:  training set based on biometric data
        val_dataset:    evaluation set based on biometric data
        epoch_index:    current epoch

    returns:
        recent loss value
    '''
    running_loss = 0.
    last_loss = 10 # highly dissimilar     
    
    # training consists in semi-random matching of selfie-ID pairs
    if args.train_new:
        model.train(True)

        # initialize dataloaders for selfies and for IDs
        selfieTrainLoader = DataLoader(train_dataset, shuffle=True)
        idTrainLoader = DataLoader(train_dataset)
        iterIDs = iter(idTrainLoader)

        last_loss_index = 0
        # batches consist of i * 13 samples, because every set contains 13 selfies
        for i, selfie_data in enumerate(tqdm(selfieTrainLoader)):
            # Every data instance consists of selfies, 1, or optionally 2, ID images, and an individual label
            selfie, id_org, selfie_label = selfie_data

            # Zero your gradients for every batch!
            optimizer.zero_grad()
            
            try:

                # Encode the selected selfie
                selfie = selfie.to(device)
                outputs = model(selfie)

                # select the correct ID as the positive sample for triplet margin loss
                inputs_org = id_org.to(device=device)
                target_org = model(inputs_org)

                # select a dissimilar ID as the negative sample for triplet margin loss
                sign = ones(1)
                while sign.item() > 0:
                    _, id, target_label = next(iterIDs)
                    sign = ones(1) if selfie_label[0]==target_label[0] else -1 * ones(1)
                    
                inputs = id.to(device=device)         # choose first ID in the list
                target_neg = model(inputs)  # generate model output

                loss = loss_fn(outputs, target_org, target_neg)#, target_neg)

                loss.backward()
                optimizer.step()

                # Gather loss and aggregate number of successfully loaded selfies
                running_loss += loss.item()

            except Exception as e:
                print(e)
            
            # save model weights and report loss
            if (i% 50 == 0 and i > 0) or i == len(selfieTrainLoader)-1:
                tsave(model.state_dict(), f'checkpoints/vggfaceepoch_{epoch_index}_loss_{(running_loss / (i - last_loss_index)):.2f}_tri.pth')
                last_loss = running_loss / (i - last_loss_index)    # loss per batch
                print('  batch {} loss: {}'.format(i, last_loss))
                running_loss = 0.

                last_loss_index = i

    # evaluation is comprehensive and generates metrics for the complete dataset
    if args.evaluate:
        model.train(False)
        y_true = []
        y_pred = []

        # compare any selfie to every target ID or a random ID out of 2 * i
        selfieValLoader = DataLoader(val_dataset, batch_size=1, shuffle=True) # initialize dataloader
        idValLoader = DataLoader(val_dataset, batch_size=1, shuffle=True) # initialize dataloader for IDs
        iterIDs = iter(idValLoader)

        for i, selfie_data in enumerate(tqdm(selfieValLoader)):
            # Add a matching sample
            selfie, id_org, selfie_label = selfie_data
            selfie = selfie.to(device=device)
            outputs = model(selfie)    # encoded selfie to compare

            inputs = id_org.to(device=device) 
            target = model(inputs)      # encoded ID to compare

            sign = ones(1) 
            y_true.append(sign.item())

            y_pred.append(1 if cosine_similarity(outputs.cpu().detach(), target.cpu().detach()) > 0.6 else -1)

            # Add a (likely) dissimilar sample
            id_data = next(iterIDs)
            _, id_rand, target_label = id_data

            inputs = id_rand.to(device=device) 
            target = model(inputs)

            sign = ones(1) if selfie_label[0]==target_label[0] else -1 * ones(1)
            y_true.append(sign.item())

            y_pred.append(1.0 if cosine_similarity(outputs.cpu().detach(), target.cpu().detach()) > 0.6 else -1.0)
            pass
        
        conf_mat = confusion_matrix(y_true, y_pred)
        labels = ["True Non-Matches", "False Matches", "False Non-Matches", "True Matches"]
        annot = [f"{labels[i]}\n{x}" for i, x in enumerate(conf_mat.ravel())]
        ax = heatmap(conf_mat, annot=np.array(annot).reshape(conf_mat.shape), cbar=True, fmt='', cmap="bone", annot_kws={"fontsize":14}, vmax=int(len(y_true)/2))
        ax.set_ylabel("Actual", fontdict={"fontsize":14})
        ax.set_xlabel("Predicted", fontdict={"fontsize":14})
        plt.savefig(f"results/performance/conf_mat_{last_loss}.png")
        plt.close()
        print(f'F1 score: {f1_score(y_true, y_pred)}')
        print(f'Accuracy: {accuracy_score(y_true, y_pred)}')
    return last_loss


# LOAD OR VISUALIZE DATASET #
# initialize the iterable dataset with a basic transform function
# dataset = MIDVDataset('data/MIDV', margin=0.1, transform=transform)
#dataset = BiometricsDataset('data/ID_dataset/selfie_id.csv', 'data/ID_dataset/Selfies ID Images dataset', transform)
dataset = ConcatDataset(
    [
        BiometricsDataset('data/ID_dataset/selfie_id.csv', 'data/ID_dataset/Selfies ID Images dataset', transform),
        MIDVDataset('data/MIDV', margin=0.1, transform=transform)
    ]
)

# shuffle and split
train_set, val_set, test_set = random_split(dataset, [0.6, 0.2, 0.2])

# visualize
if args.display:
    loader = DataLoader(dataset, shuffle=True)

    # display random (successfully transformed) examples, warnings are printed
    fig, axes = plt.subplots(1,2)
    for customDsSelfies, customDsID, label in tqdm(loader):
        if type(customDsSelfies[0]) != type(Tensor()):
            break
        img, img2 = inverse_norm(customDsSelfies[0]), inverse_norm(customDsID[0])
        img, img2 = tpermute(img, (1, 2, 0)), tpermute(img2, (1, 2, 0))
        axes[0].imshow(img)
        axes[1].imshow(img2)
        plt.savefig("results/view.png")
        print(label)
        input("Press enter to continue")
    plt.close()
    exit()

# TRAIN MODEL #
for epoch in range(start_epoch, 9):
    run_one_epoch(train_set, val_set, epoch)


