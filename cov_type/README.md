## Cover type problem

Multi class classification problem tackled with a MLP. 

Files:
- config.py: core file with the standard values hardcoded and safety checks. Typehints (e.g. seed: int = 42) used for readability. 
My idea is to create an MLP with 2 hidden layer (128,32), and keep a standard batch of 32 for training. Relu is the default activation function. The baseline has no dropout. 
The__post_init__ serves as a prelimnary test to avoid wrong hyperparamenters during the configuration. 


- data.py: loading dataset and preprocessing. 7 classes, shape (581012,54), available in scikit-learn
