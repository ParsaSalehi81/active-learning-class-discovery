# Foundational references

1. Burr Settles. [Active Learning Literature Survey](https://sfu-db.github.io/cmpt884-fall16/Papers/settles.activelearning.pdf). 2009. Introduces pool-based active learning and the uncertainty criteria used here.
2. Ozan Sener and Silvio Savarese. [Active Learning for Convolutional Neural Networks: A Core-Set Approach](https://arxiv.org/abs/1708.00489). ICLR 2018. Motivates selecting a batch that covers the feature space using distances to existing centers.
3. Dan Pelleg and Andrew Moore. [Active Learning for Anomaly and Rare-Category Detection](https://papers.neurips.cc/paper_files/paper/2004/hash/8c59fd6fbe0e9793ec2b27971221cace-Abstract.html). NeurIPS 2004. Frames category discovery as a label acquisition problem. Here the missing class is absent from the initial labels but plentiful in the pool.
4. [Official CIFAR-10 dataset page](https://www.cs.toronto.edu/~kriz/cifar.html). Documents the class composition and standard training and test partitions.
