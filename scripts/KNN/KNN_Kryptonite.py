"""
References for KNN Algorithm Implementation:
1. Sakshi, T. (2025). K-Nearest Neighbor(KNN) algorithm. Retrieved from https://www.geeksforgeeks.org/machine-learning/k-nearest-neighbours/

Used to understand the overall algorithm and the distance calulation formulas

2. Wang, J. (2021). Intro to ML Lab 2: K-Nearest Neighbours. Retrieved from https://colab.research.google.com/drive/1BWWUEq1S-h3ezFKBYugsKlP_xixNKx3x?usp=sharing 

Used to understand how the overall algorithm works, and how to fit and predict using KNN

3. Dudani, S. A. (1976). The distance-weighted K-nearest-neighbor rule. IEEE Transactions on Systems, Man, and Cybernetics, SMC-6(4), 325–327. doi:10.1109/tsmc.1976.5408784 

Used for the Weighted formula for weighted KNN by distance in label_sorter function

"""


import numpy as np
import os
import matplotlib.pyplot as plt
import json

class KNN_classifier:
    # KNN classifier, with k nearest neighbours, distance can be calculated by euclidean or manhattan
    def __init__(self, k = 4, distance_type = "euclidean", weight = "None"):
        self.k = k
        self.distance_type = distance_type
        self.train_set = None
        self.train_labels = None
        self.weight = weight

    def fit(self, train_set, train_labels):
        self.train_set = train_set
        self.train_labels = train_labels

    def predict(self, test_set):

        test_set_predictions = []
        for test_point in test_set:
            distance_array = self.distance_between_test_point_and_train_set(test_point, self.train_set)
            index_of_k_nearest_neighbours = self.index_of_k_nearest_neighbors(distance_array, self.k)
            k_nearest_labels = self.train_labels[index_of_k_nearest_neighbours]
            k_nearest_distance_array = distance_array[index_of_k_nearest_neighbours]
            # k_nearest_labels are in order of closeness from test point
            predicted_label = self.label_sorter(k_nearest_labels, k_nearest_distance_array)
            test_set_predictions.append(predicted_label)

        return np.array(test_set_predictions)

    def distance_between_test_point_and_train_set(self, test_point, train_set):
        """
        Arguments:
        test_point - single data point Numpy array of shape (n,)
        where n is the number of features
        train_set - Numpy array of shape (m, n)
        where m is the number of data points and n is the number of features
    
        Returns:
        distance_array (Numpy array) - array of distances between that test point and the training set
        """
        distances = []

        # using Numpy vector operations, we sum the value along axis 1 to ensure an ouput of shape (m,)
        if self.distance_type == "euclidean":
            distances = np.sqrt(np.sum((test_point - train_set)**2, axis = 1))
        elif self.distance_type == "manhattan":
            distances = np.sum(np.abs(test_point - train_set), axis = 1)

        else: # else default is euclidean
            distances = np.sqrt(np.sum((test_point - train_set)**2, axis = 1))

        distance_array = np.array(distances)
    
        return distance_array

    def index_of_k_nearest_neighbors(self, distance_array, k):
        """
        Arguments:
        distance_array (Numpy array) - Numpy array of shape (m,), where m is the number of data points in the training set
        k (int) - the K nearest neighbours to consider from data point

        Returns:
        index_of_k_nearest (Numpy array) - index array of the k nearest neighbors
        """
        index_of_k_nearest = np.argsort(distance_array)[0:k]

        return index_of_k_nearest

    def label_sorter(self, labels, distance_array):
        """
        Arguments:
        labels (Numpy array) - Numpy array of shape (k,), with the labels of the k nearest neigbours
        Labels are in order of which neighbour is closest
        The first label belongs to the closest neighbour which will have highest weightage if weighed by distance
        Returns:
        predicted_label (int) - either 0 or 1
        """
        # Since is binary classification
        label0_count = 0
        label1_count = 0
        if self.weight == "None":
            for label in labels:
                if label == 0:
                    label0_count += 1
                else:
                    label1_count += 1

            if label1_count > label0_count:
                return 1
            else:
                return 0
            
        # weighted by distance, the first neighbour has the highest weightage

        elif self.weight == "distance":
            for i in range(len(labels)):
                # distance_array[-1] is distance_k
                # distance_array[0] is distance_1
                if distance_array[-1] != distance_array[0]:
                    weight = (distance_array[-1] -distance_array[i])/(distance_array[-1] - distance_array[0])  # since first index is zero
                else:
                    weight = 1
                if labels[i] == 0:
                    label0_count += weight * 1
                else:
                    label1_count += weight * 1
            
            if label1_count > label0_count:
                return 1
            else:
                return 0


def data_split(data, labels, validation_split = 0.2, test_split = 0.2):
    train_split = 1 - validation_split - test_split
    train_set = data[:int(train_split * len(data))]
    train_labels = labels[:int(train_split * len(labels))]
    validation_set = data[int(train_split * len(data)):int((train_split + validation_split) * len(data))]
    validation_labels = labels[int(train_split * len(labels)):int((train_split + validation_split) * len(labels))]
    test_set = data[int((train_split + validation_split) * len(data)):]
    test_labels = labels[int((train_split + validation_split) * len(labels)):]

    return train_set, train_labels, validation_set, validation_labels, test_set, test_labels


def accuracy(true_labels, predicted_labels):
    correct_count = 0
    for index in range(len(true_labels)):
        if true_labels[index] == predicted_labels[index]:
            correct_count += 1
    accuracy_score = correct_count / len(true_labels)

    return accuracy_score


plot = {}
# Tuning of parameter K on validation set, trying out on the different n data sets
# can change out for euclidean or manhattan, only euclidean shown and weighted by distance shown
for n in [10,12,14,16,18,20]:
    plot[n] = {}
    for k in range(3,10):

        data_n_features = np.load(f"Datasets/kryptonite-{n}-X.npy")
        labels_n_features = np.load(f"Datasets/kryptonite-{n}-y.npy")
        train_set, train_labels, validation_set, validation_labels, test_set, test_labels = data_split(data_n_features, labels_n_features)
        kryptonite_n = KNN_classifier(k=k, distance_type="euclidean", weight="distance")
        kryptonite_n.fit(train_set, train_labels)
        predictions_validation = kryptonite_n.predict(validation_set)
        print("n=", n, "k=", k, "accuracy=", accuracy(validation_labels, predictions_validation))
        plot[n][k] = accuracy(validation_labels, predictions_validation)

# Save results to JSON file
output_dir = 'models/KNN'
os.makedirs(output_dir, exist_ok=True)
results_file = os.path.join(output_dir, 'knn_results.json')

# Convert plot dictionary to JSON-friendly format
results_to_save = {
    'validation_accuracies': {str(n): {str(k): float(acc) for k, acc in plot[n].items()} for n in plot.keys()},
    'configuration': {
        'k_range': list(range(3, 10)),
        'distance_type': 'euclidean',
        'weight': 'distance',
        'train_split': 0.6,
        'validation_split': 0.2,
        'test_split': 0.2
    }
}

with open(results_file, 'w') as f:
    json.dump(results_to_save, f, indent=2)

print(f"\nResults saved to '{results_file}'")
print(f"You can now use the 'notebooks/KNN/KNN_Plots.ipynb' notebook to regenerate plots.")



# Code to print the accuracy results for test set, with the best k
# for this case best result found for k=5, euclidean, weighted by distance
"""
# Accuracy Results on Test set
for n in [10,12,14,16,18,20]:
    plot[n] = {}
    data_n_features = np.load(f"Datasets/kryptonite-{n}-X.npy")
    labels_n_features = np.load(f"Datasets/kryptonite-{n}-y.npy")
    train_set, train_labels, validation_set, validation_labels, test_set, test_labels = data_split(data_n_features, labels_n_features)
    kryptonite_n = KNN_classifier(k=5, distance_type = "euclidean", weight="distance")
    kryptonite_n.fit(train_set, train_labels)
    predictions_test = kryptonite_n.predict(test_set)
    print(accuracy(test_labels, predictions_test))
    plot[n][5] = accuracy(test_labels, predictions_test)
"""
"""
for n in plot.keys():
# x axis is k from 3 to 9, and y axis is accuracy
    plt.plot(range(3,10),[plot[n][k] for k in range(3,10)], label=f"n={n}")
"""



