import numpy as np
import itertools
import tensorflow as tf
import matplotlib.pyplot as plt
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'  

# Binary Classification Model for Training on Pairs
# Used Logic from previous assignments, just modified a little.
class Binary_ANN_Backpropagation:
    def __init__(self):
        self.input_layer_size = 28 * 28 * 2  
        self.hidden_layer_size = 64
        self.output_layer_size = 1  # As we want binary output: same or different  // If we use softmax then output size = 2

        # Initializing weights and biases
        self.W_ij = np.random.randn(self.input_layer_size, self.hidden_layer_size)
        self.W_jk = np.random.randn(self.hidden_layer_size, self.output_layer_size)
        self.bias_hidden_layer = np.zeros((1, self.hidden_layer_size))
        self.bias_output_layer = np.zeros((1, self.output_layer_size))

    def sigmoid(self, layer):
        return 1 / (1 + np.exp(-layer))

    def sigmoid_derivative(self, layer):
        f = self.sigmoid(layer)
        return f * (1 - f)

    def mean_squared_error_loss(self, actual, target):
        return np.mean((target - actual) ** 2)

    def NN_passforward(self, data):
        
        self.net_hidden_layer = np.dot(data, self.W_ij) + self.bias_hidden_layer
        self.hidden_layer_output = self.sigmoid(self.net_hidden_layer)
        self.net_output_layer = np.dot(self.hidden_layer_output, self.W_jk) + self.bias_output_layer
        return self.sigmoid(self.net_output_layer)

    def NN_backpropogation_Learning(self, data, target, learning_rate):

        output_error = self.output - target
        gradient_output_layer = output_error * self.sigmoid_derivative(self.net_output_layer)
        error_hidden_layer = gradient_output_layer.dot(self.W_jk.T)
        gradient_hidden_layer = error_hidden_layer * self.sigmoid_derivative(self.hidden_layer_output)

        # We are updating weights and biases
        self.W_ij -= np.dot(data.T, gradient_hidden_layer) * learning_rate / target.shape[0]
        self.W_jk -= np.dot(self.hidden_layer_output.T, gradient_output_layer) * learning_rate / target.shape[0]
        self.bias_hidden_layer -= np.sum(gradient_hidden_layer, axis=0) * learning_rate / target.shape[0]
        self.bias_output_layer -= np.sum(gradient_output_layer, axis=0) * learning_rate / target.shape[0]

    def Train_Model(self, data, target, learning_rate, iterations):
        loss_history = []
        accuracy_history = []
        for i in range(iterations + 1):
            # Executing forwardpass and backpropagation
            self.output = self.NN_passforward(data)
            self.NN_backpropogation_Learning(data, target, learning_rate)
            
            # Tracking loss and accuracy for further analysis
            loss = self.mean_squared_error_loss(self.output, target)
            predictions = (self.output > 0.5).astype(int)
            accuracy = np.mean(predictions == target)
            loss_history.append(loss)
            accuracy_history.append(accuracy)

            if i % 20 == 0:
                print("\nIteration:", i, "Loss:", round(loss, 4), " Accuracy:", round(accuracy * 100, 4), "%")
            

        return loss_history, accuracy_history

    def predict(self, data):
        output = self.NN_passforward(data)
        return (output > 0.5).astype(int)

# Generating pairs of images and labels for binary classification
def generate_pairs(images, labels):
    pairs = []
    targets = []
    for (i, j) in itertools.combinations(range(len(images)), 2):
        pair = np.concatenate([images[i], images[j]])
        pairs.append(pair)
        targets.append(1 if np.argmax(labels[i]) == np.argmax(labels[j]) else 0)

    # Printing the number of pairs generated
    print("\nNumber of pairs generated:", len(pairs))

    return np.array(pairs), np.array(targets).reshape(-1, 1)






# For Multiclass
# Used logic and code from previous assignments for multiclass with some changes.
class Multiclass_ANN_Backpropagation:
    def __init__(self, input_layer_size=28*28, hidden_layer_sizes=[64], output_layer_size=10):
        self.input_layer_size = input_layer_size
        self.hidden_layer_sizes = hidden_layer_sizes
        self.output_layer_size = output_layer_size

        # Initializing weights and biases for each layer
        self.weights = []
        self.biases = []

        # Input to first hidden layer
        prev_layer_size = self.input_layer_size

        for layer_size in self.hidden_layer_sizes:
            self.weights.append(np.random.randn(prev_layer_size, layer_size))
            self.biases.append(np.zeros((1, layer_size)))
            prev_layer_size = layer_size

        # Last hidden layer to output layer
        self.weights.append(np.random.randn(prev_layer_size, self.output_layer_size))
        self.biases.append(np.zeros((1, self.output_layer_size)))

    def ANN_softmax(self, layer):
        exp_values = np.exp(layer - np.max(layer, axis=1, keepdims=True))
        return exp_values / np.sum(exp_values, axis=1, keepdims=True)

    def ANN_softmax_derivative(self, output, target):
        return output - target

    def ANN_categorical_cross_entropy_loss(self, actual, target):
        return -np.mean(np.sum(target * np.log(actual + 1e-9), axis=1))

    def NN_passforward(self, data):
        self.layer_outputs = [data]
        for i in range(len(self.hidden_layer_sizes)):
            net_input = np.dot(self.layer_outputs[-1], self.weights[i]) + self.biases[i]
            layer_output = 1 / (1 + np.exp(-net_input))  # Sigmoid activation for hidden layers
            self.layer_outputs.append(layer_output)

        # Output layer
        net_output = np.dot(self.layer_outputs[-1], self.weights[-1]) + self.biases[-1]
        return self.ANN_softmax(net_output) #After the final layer, we apply softmax function, converting the network’s output into probabilities for each class.

    def NN_backpropagation_Learning(self, data, target, learning_rate):
        output_error = self.ANN_softmax_derivative(self.output, target)
        gradient_output_layer = output_error

        gradients = [gradient_output_layer]
        for i in reversed(range(len(self.hidden_layer_sizes))):
            error_hidden_layer = gradients[-1].dot(self.weights[i + 1].T)
            gradient_hidden_layer = error_hidden_layer * self.layer_outputs[i + 1] * (1 - self.layer_outputs[i + 1])
            gradients.append(gradient_hidden_layer)
        
        gradients = gradients[::-1]  # Reversing the gradients to match layer order

        # Update weights and biases
        for i in range(len(self.weights)):
            self.weights[i] -= np.dot(self.layer_outputs[i].T, gradients[i]) * learning_rate / target.shape[0]
            self.biases[i] -= np.sum(gradients[i], axis=0) * learning_rate / target.shape[0]

    def Train_Model(self, data, target, learning_rate, iterations):
        loss_history = []
        accuracy_history = []
        for i in range(iterations + 1):
            self.output = self.NN_passforward(data)
            self.NN_backpropagation_Learning(data, target, learning_rate)
            loss = self.ANN_categorical_cross_entropy_loss(self.output, target)
            predictions = np.argmax(self.output, axis=1)
            accuracy = np.mean(predictions == np.argmax(target, axis=1))
            loss_history.append(loss)
            accuracy_history.append(accuracy)

            if i % 20 == 0:
                print("\nIteration:", i, "Loss:", round(loss, 4), " Accuracy:", round(accuracy * 100, 4), "%")

        return loss_history, accuracy_history

# Loading and Preprocessing the MNIST dataset
(train_images, train_labels), (test_images, test_labels) = tf.keras.datasets.mnist.load_data()

# Normalize the data
scale_factor = 255.0
train_images = train_images.reshape((60000, 28 * 28)).astype('float32') / scale_factor
test_images = test_images.reshape((10000, 28 * 28)).astype('float32') / scale_factor

# Convert labels to one-hot encoding
train_labels = np.eye(10)[train_labels]
test_labels = np.eye(10)[test_labels]

# Selecting 100 images per class (0-9) from the training set
selected_train_images = []
selected_train_labels = []

for digit in range(10):
    digit_indices = np.where(np.argmax(train_labels, axis=1) == digit)[0]
    selected_indices = np.random.choice(digit_indices, 100, replace=False) #Replace=False: Ensures that the same index is not selected more than once.
    selected_train_images.extend(train_images[selected_indices])
    selected_train_labels.extend(train_labels[selected_indices])

# Convert lists to numpy arrays for use in model training
selected_train_images = np.array(selected_train_images)
selected_train_labels = np.array(selected_train_labels)

# Set learning rate and number of iterations
Learning_Coefficient = 0.48
iterations = 100
print("\nLearning Rate =", Learning_Coefficient, "\nIterations =", iterations)

# Initialize and train the multiclass model with chosen layer sizes
hidden_layers = [128, 64]  
multiclass_nn = Multiclass_ANN_Backpropagation(hidden_layer_sizes=hidden_layers)

print("\n\nStarting Multiclass Classification on Subset...\n")
loss_history_multiclass, accuracy_history_multiclass = multiclass_nn.Train_Model(selected_train_images, selected_train_labels, Learning_Coefficient, iterations)

# Plot training loss and accuracy over iterations
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(loss_history_multiclass, label="Training Loss")
plt.xlabel("Iterations")
plt.ylabel("Loss")
plt.title("Training Loss over Iterations")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(accuracy_history_multiclass, label="Training Accuracy")
plt.xlabel("Iterations")
plt.ylabel("Accuracy")
plt.title("Training Accuracy over Iterations")
plt.legend()

plt.tight_layout()
plt.show()

# Testing the model on the full test set
test_predictions = np.argmax(multiclass_nn.NN_passforward(test_images), axis=1)
test_accuracy = np.mean(test_predictions == np.argmax(test_labels, axis=1))
print("\nTest Accuracy on Full Test Set: ", round(test_accuracy * 100, 4), "%")


print("\n- - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - \n ")

#Binary Classfication:

print("\nStarting Binary Classification on Pairs...\n")
# Converting lists to numpy arrays
train_images = np.array(selected_train_images)
train_labels = np.array(selected_train_labels)



# Generate all possible pairs for training
train_pairs, train_targets = generate_pairs(train_images, train_labels)

# Initializing and train the model
binary_nn = Binary_ANN_Backpropagation(  )
loss_history_binary_classification, accuracy_history_binary_classification = binary_nn.Train_Model(train_pairs, train_targets, Learning_Coefficient, iterations)

# My k-selection logic is based on training confidence scores
def Binary_Classification_Selecting_Optimal_K(binary_nn, train_images, train_labels, max_k):
    k_confidences = []
    
    for k in range(1, max_k + 1):
        confidences = []
        
        # Randomly sample images and evaluate k nearest neighbors within the same class
        for idx in range(len(train_images)):
            test_sample = train_images[idx]
            true_class = train_labels[idx]
            
            # Evaluating confidence based on `k` samples from each class
            votes = np.zeros(10)
            for class_digit in range(10):
                class_samples = train_images[np.argmax(train_labels, axis=1) == class_digit][:k] #Selecting k Samples for the Current Class

                for sample in class_samples:
                    pair = np.concatenate([test_sample.flatten(), sample.flatten()]).reshape(1, -1) #Forming the Input Pair for Prediction
                    prediction = binary_nn.predict(pair)
                    if prediction == 1:
                        votes[class_digit] += 1
            
            # Recording the confidence of the correct class prediction for each sample
            confidence = votes[np.argmax(true_class)] / k

            confidences.append(confidence)
        
        # Averaging the confidence across all samples for current `k`
        avg_confidence = np.mean(confidences)
        k_confidences.append((k, avg_confidence))
        print("k = ",k," , Average Confidence: ",round(avg_confidence,4))
    
    # Selecting the k with the highest average confidence score
    optimal_k = max(k_confidences, key=lambda x: x[1])[0]
    return optimal_k

# Determining the optimal `k` for prediction
optimal_k = Binary_Classification_Selecting_Optimal_K(binary_nn, train_images, train_labels, 12)
print("Optimal k selected : ",optimal_k)

# Plot training loss and accuracy over iterations
plt.figure(figsize=(12, 5))

# Loss plot
plt.subplot(1, 2, 1)
plt.plot(loss_history_binary_classification, label="Training Loss")
plt.xlabel("Iterations")
plt.ylabel("Loss")
plt.title("Training Loss over Iterations")
plt.legend()

# Accuracy plot
plt.subplot(1, 2, 2)
plt.plot(accuracy_history_binary_classification, label="Training Accuracy")
plt.xlabel("Iterations")
plt.ylabel("Accuracy")
plt.title("Training Accuracy over Iterations")
plt.legend()

plt.tight_layout()
plt.show()

# Convert test_labels from one-hot encoding to integer labels
test_labels_int = np.argmax(test_labels, axis=1)

# Prediction function using the optimal k value
def predict_class(binary_nn, test_sample, test_images, test_labels, k):
    vote_counts = np.zeros(10)  # Array to count votes for each class (0-9)

    #print("\nNumber of pairs generated (10*k): ",10 * k ,"\n")

    for class_digit in range(10):
        # Selecting k random samples from each class
        class_samples = test_images[test_labels == class_digit][:k]  # Use integer labels instead of one-hot encoded
        for sample in class_samples:
            # Creating a pair with the test sample and class sample, and predict
            pair = np.concatenate([test_sample.flatten(), sample.flatten()]).reshape(1, -1)
            prediction = binary_nn.predict(pair)

            if prediction == 1:  # Increment vote if the model predicts they are the same class
                vote_counts[class_digit] += 1
    
    return np.argmax(vote_counts)  # Return class with the most votes

# Evaluate on a subset of the test data
correct_predictions = 0
for i in range(100):  # Testing on the first 100 samples
    test_sample = test_images[i]
    true_class = test_labels_int[i]  # Use integer labels for comparison
    predicted_class = predict_class(binary_nn, test_sample, test_images, test_labels_int, k=optimal_k)  # Pass integer labels
    if predicted_class == true_class:
        correct_predictions += 1

# Printing accuracy on test subset
accuracy = correct_predictions / 100
print("\nTest Accuracy (on first 100 samples): ", round(accuracy * 100, 4),"%")


""" -------------------------------------Combined Graph-----------------------------------------------------------------------------"""
plt.figure(figsize=(12, 5))

# Loss plot
plt.subplot(1, 2, 1)
plt.plot(loss_history_multiclass, label="Multiclass Model Loss", color='orange')
plt.plot(loss_history_binary_classification, label="Binary Model Loss", color='blue')
plt.xlabel("Iterations")
plt.ylabel("Loss")
plt.title("Loss Function Comparison")
plt.legend()

# Accuracy plot
plt.subplot(1, 2, 2)
plt.plot(accuracy_history_multiclass, label="Multiclass Model Accuracy", color='orange')
plt.plot(accuracy_history_binary_classification, label="Binary Model Accuracy", color='blue')
plt.xlabel("Iterations")
plt.ylabel("Accuracy")
plt.title("Accuracy Function Comparison")
plt.legend()

plt.tight_layout()
plt.show()

