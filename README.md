# Beyond Attribution: Concept-level Explanations for Deep Similarity Models


BiCRP is the name of three novel approaches for attributional interpretability in deep similarity models. Visualize the relevance of channels with second-order explanations. 

## Installing dependencies
```
```

## Quickstart
The first BiCRP approach connects regions of interest between two images with respect to one NN channel. It answers the question of *what* looks similar under *which condition*. To apply this approach with your model weights (in checkpoints) and a layer of your choice, run e. g.
```
uv run -m script.concept_filtered -w="vggfaceepoch_5_loss_0.24_tri.pth" -l="features.conv_5_3"
```


The second BiCRP approach finds samples that maximize the similarity of ...


## Directory structure

## Authors and acknowledgment
Show your appreciation to those who have contributed to the project.

## License
For open source projects, say how it is licensed.

## Project status
If you have run out of energy or time for your project, put a note at the top of the README saying that development has slowed down or stopped completely. Someone may choose to fork your project or volunteer to step in as a maintainer or owner, allowing your project to keep going. You can also make an explicit request for maintainers.
