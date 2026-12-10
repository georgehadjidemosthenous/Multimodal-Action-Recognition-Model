# Multi Modality Action Recognition Models

The goal was to expiremnt with different modalities/combinations/architectures than maximazing the clasification matrics.

The modalities in the data set include: Egocentric Video, Exocnetric Video, Motion Captioring data, Gaze Attentation, Text Annotations. 

For feature extraction transfer learning was mainly used, due to a the small and complex dataset.
Visuals->ResNet18, Text->MiniLMv6

The data of this projects are confidential.

The experiment are all based on a 5-fold group divided CV, that prevents any data lekeage within folds and the final test split.

The experiments include:

Experiments
  1) Individual Modalities, using multinomial logistic regression. " 
  2) Combinations of any 3 modalities, using multinomial logistic regression
  3) Developing a custom PointNet and using different different methods for sequential ordering (BiGRU, Order-aware pooling)
  4) Fusion Model using the custom poiNet and the other modalities embeddings combining into an MLP
  5) CliP Model, with an image (egocentric, exocentric) and text pairs into a Multinomial LR head. 
