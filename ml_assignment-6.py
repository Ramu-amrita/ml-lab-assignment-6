import numpy as np
import pandas as pd
from collections import Counter
from math import log2
from sklearn.tree import DecisionTreeClassifier, plot_tree
import matplotlib.pyplot as plt



def load_dataset(file_path):
    
    dataset = pd.read_csv(file_path)
    
    dataset = dataset.drop(columns=["name"])

    feature_data = dataset.drop("status", axis=1)
    target_data = dataset["status"]

    return feature_data, target_data



def calculate_entropy(target_values):
    total_samples = len(target_values)

    
    class_counts = Counter(target_values)

    entropy_value = 0

    
    for count in class_counts.values():
        probability = count / total_samples
        entropy_value -= probability * log2(probability)

    return entropy_value



def equal_width_binning(column_data, number_of_bins=4):
    column_data = np.array(column_data)

    minimum_value = np.min(column_data)
    maximum_value = np.max(column_data)

    
    bin_width = (maximum_value - minimum_value) / number_of_bins

    
    binned_values = np.floor((column_data - minimum_value) / bin_width)

    
    binned_values[binned_values == number_of_bins] = number_of_bins - 1

    return binned_values.astype(int)



def equal_frequency_binning(column_data, number_of_bins=4):
    column_data = np.array(column_data)

   
    quantile_values = np.linspace(0, 1, number_of_bins + 1)

    
    bin_edges = np.quantile(column_data, quantile_values)

    
    binned_values = np.digitize(column_data, bin_edges[1:-1])

    return binned_values



def apply_binning(column_data, number_of_bins=4, binning_method="equal_width"):
    if binning_method == "equal_width":
        return equal_width_binning(column_data, number_of_bins)

    elif binning_method == "equal_frequency":
        return equal_frequency_binning(column_data, number_of_bins)

    else:
        raise ValueError("Invalid binning method selected")



def bin_entire_dataset(feature_data, number_of_bins=4, binning_method="equal_width"):
    binned_dataset = feature_data.copy()

    for column_name in feature_data.columns:
        binned_dataset[column_name] = apply_binning(
            feature_data[column_name],
            number_of_bins,
            binning_method
        )

    return binned_dataset



def calculate_gini_index(target_values):
    total_samples = len(target_values)

    class_counts = Counter(target_values)

    gini_value = 1

    # Apply Gini formula
    for count in class_counts.values():
        probability = count / total_samples
        gini_value -= probability ** 2

    return gini_value



def calculate_information_gain(feature_dataset, target_values, selected_feature):
    total_entropy = calculate_entropy(target_values)

    unique_feature_values = np.unique(feature_dataset[selected_feature])

    weighted_entropy = 0

    
    for value in unique_feature_values:
        filtered_target = target_values[feature_dataset[selected_feature] == value]

        weight = len(filtered_target) / len(target_values)

        weighted_entropy += weight * calculate_entropy(filtered_target)

    information_gain = total_entropy - weighted_entropy

    return information_gain



def find_best_split_feature(feature_dataset, target_values):
    feature_gains = {}

    
    for column_name in feature_dataset.columns:
        feature_gains[column_name] = calculate_information_gain(
            feature_dataset,
            target_values,
            column_name
        )

    
    best_feature = max(feature_gains, key=feature_gains.get)

    return best_feature, feature_gains



class TreeNode:
    def __init__(self, feature_name=None, prediction=None, child_nodes=None):
        self.feature_name = feature_name
        self.prediction = prediction
        self.child_nodes = child_nodes



def build_custom_tree(feature_dataset, target_values):

    # If all target values are same, return leaf node
    if len(set(target_values)) == 1:
        return TreeNode(prediction=target_values.iloc[0])

    # If no features are left, return majority class
    if feature_dataset.empty:
        majority_class = Counter(target_values).most_common(1)[0][0]
        return TreeNode(prediction=majority_class)

    # Find best feature to split
    best_feature, _ = find_best_split_feature(feature_dataset, target_values)

    tree_root = TreeNode(feature_name=best_feature, child_nodes={})

    # Create child nodes for each unique value
    for value in np.unique(feature_dataset[best_feature]):

        reduced_features = feature_dataset[
            feature_dataset[best_feature] == value
        ].drop(columns=[best_feature])

        reduced_target = target_values[
            feature_dataset[best_feature] == value
        ]

        tree_root.child_nodes[value] = build_custom_tree(
            reduced_features,
            reduced_target
        )

    return tree_root


# ---------------------------------------------------
# Visualize Decision Tree using sklearn
# ---------------------------------------------------
def show_decision_tree(feature_dataset, target_values):
    model = DecisionTreeClassifier()

    # Train the model
    model.fit(feature_dataset, target_values)

    # Plot the tree
    plt.figure(figsize=(15, 8))
    plot_tree(
        model,
        feature_names=feature_dataset.columns,
        class_names=["Healthy", "Parkinsons"],
        filled=True
    )

    plt.title("Decision Tree Visualization")
    plt.show()

    return model



def show_decision_boundary(feature_dataset, target_values):
    model = DecisionTreeClassifier()

    
    model.fit(feature_dataset, target_values)

    
    x_min = feature_dataset.iloc[:, 0].min() - 1
    x_max = feature_dataset.iloc[:, 0].max() + 1

    y_min = feature_dataset.iloc[:, 1].min() - 1
    y_max = feature_dataset.iloc[:, 1].max() + 1

    # Create mesh grid
    x_grid, y_grid = np.meshgrid(
        np.arange(x_min, x_max, 0.1),
        np.arange(y_min, y_max, 0.1)
    )

    # Predict for every point in the mesh
    prediction_grid = model.predict(
        np.c_[x_grid.ravel(), y_grid.ravel()]
    )

    prediction_grid = prediction_grid.reshape(x_grid.shape)

    # Plot boundary
    plt.figure(figsize=(10, 6))
    plt.contourf(x_grid, y_grid, prediction_grid, alpha=0.4)

    plt.scatter(
        feature_dataset.iloc[:, 0],
        feature_dataset.iloc[:, 1],
        c=target_values,
        edgecolors="black"
    )

    plt.xlabel(feature_dataset.columns[0])
    plt.ylabel(feature_dataset.columns[1])
    plt.title("Decision Boundary")
    plt.show()

    return model



def main():

    # Load Parkinson's dataset
    feature_data, target_data = load_dataset("parkinsons.csv")

    # Convert continuous values into bins
    binned_features = bin_entire_dataset(
        feature_data,
        number_of_bins=4,
        binning_method="equal_width"
    )

    # Calculate entropy
    entropy_result = calculate_entropy(target_data)
    print("Entropy :", entropy_result)

    # Calculate gini index
    gini_result = calculate_gini_index(target_data)
    print("Gini Index :", gini_result)

    # Find best feature using information gain
    best_feature, all_feature_gains = find_best_split_feature(
        binned_features,
        target_data
    )

    print("\nBest Feature (Root Node) :", best_feature)

    print("\nInformation Gain for All Features :")
    for feature_name, gain_value in all_feature_gains.items():
        print(feature_name, ":", gain_value)

    # Build custom decision tree
    custom_tree = build_custom_tree(binned_features, target_data)

    print("\nCustom Decision Tree Built Successfully")

    # Show tree visualization
    show_decision_tree(binned_features, target_data)

    # Show decision boundary using first two features
    show_decision_boundary(
        binned_features.iloc[:, :2],
        target_data
    )


if __name__ == "__main__":
    main()