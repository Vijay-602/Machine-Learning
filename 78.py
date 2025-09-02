import numpy as np
import pandas as pd
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.metrics import f1_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Embedding, Flatten
from tensorflow.keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam


np.random.seed(123)
#DATASET-1
# Step 1: Read emoticon dataset
train_emoticon_df = pd.read_csv("datasets/train/train_emoticon.csv")
train_emoticon_X = train_emoticon_df['input_emoticon'].tolist()
train_emoticon_Y = train_emoticon_df['label'].tolist()

valid_emoticon_df = pd.read_csv("datasets/valid/valid_emoticon.csv")
valid_emoticon_X = valid_emoticon_df['input_emoticon'].tolist()
valid_emoticon_Y = valid_emoticon_df['label'].tolist()

test_emoticon_X = pd.read_csv("datasets/test/test_emoticon.csv")['input_emoticon'].tolist()

# Step 2: Convert lists to NumPy arrays
train_emoticon_X = np.array(train_emoticon_X)
valid_emoticon_X = np.array(valid_emoticon_X)
test_emoticon_X = np.array(test_emoticon_X)

# Ensure labels are NumPy arrays
train_emoticon_Y = np.array(train_emoticon_Y)
valid_emoticon_Y = np.array(valid_emoticon_Y)

# Step 3: Concatenate all texts to get unique characters
all_texts = ''.join(train_emoticon_X.flatten()) + ''.join(valid_emoticon_X.flatten()) + ''.join(test_emoticon_X.flatten())
unique_characters = np.unique(list(all_texts))

# Step 4: Create character-to-index mapping
char_to_index = {char: idx + 1 for idx, char in enumerate(unique_characters)}  # Index starts from 1 for embedding
num_classes = len(unique_characters) + 1  # Include 0 for padding

# Step 5: Convert sequences to integer sequences
def convert_to_sequences(sequences):
    return [[char_to_index[char] for char in seq] for seq in sequences]

# Convert to integer sequences
X_train = convert_to_sequences(train_emoticon_X)
X_valid = convert_to_sequences(valid_emoticon_X)
X_test = convert_to_sequences(test_emoticon_X)

# Step 6: Pad sequences to a fixed length
max_len = 13  # Fixed sequence length
X_train = pad_sequences(X_train, maxlen=max_len, padding='post')
X_valid = pad_sequences(X_valid, maxlen=max_len, padding='post')
X_test = pad_sequences(X_test, maxlen=max_len, padding='post')

# Function to create and compile the model
def create_model():
    embedding_dimension = 4  # Reduced embedding dimension
    model = Sequential()
    model.add(Embedding(input_dim=num_classes, output_dim=embedding_dimension, input_length=max_len))  # Added input_length
    model.add(Flatten())
    model.add(Dense(8, activation='relu'))  # Reduced number of neurons in Dense layer
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

# Step 7: Experiment with different training set sizes
percentages = [1.0]
validation_accuracies = []  # List to store validation accuracies

for percentage in percentages:
    # Determine the number of samples to use
    num_samples = int(len(X_train) * percentage)

    # Select the subset of training data
    subset_X = X_train[:num_samples]
    subset_Y = train_emoticon_Y[:num_samples]

    # Use EarlyStopping to prevent overfitting and reduce unnecessary epochs
    early_stopping = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)

    # Step 8: Create and train the model
    model = create_model()
    history = model.fit(subset_X, subset_Y, epochs=20, batch_size=64,
                        validation_data=(X_valid, valid_emoticon_Y),
                        callbacks=[early_stopping], verbose=0)


   
test_predictions = model.predict(X_test)
# Convert probabilities to binary predictions (0 or 1)
test_predictions_binary = (test_predictions > 0.5).astype(int)

# Save predictions to a .txt file
with open('pred_emoticon.txt', 'w') as f:
    for prediction in test_predictions_binary.flatten():
        f.write(f"{prediction}\n")

print("Test predictions saved to 'pred_emoticon.txt'.")

#DATA-SET-2


# Load the data
train_feat = np.load('train_feature.npz', allow_pickle=True)
valid_feat = np.load('valid_feature.npz', allow_pickle=True)
test_feat = np.load('test_feature.npz', allow_pickle=True)  # Test data

# Extract features and labels from the datasets
train_feat_X = train_feat['features']  # Features from the train set
train_feat_Y = train_feat['label']     # Labels from the train set

valid_feat_X = valid_feat['features']  # Features from the validation set
valid_feat_Y = valid_feat['label']     # Labels from the validation set

test_feat_X = test_feat['features']    # Features from the test set (no labels)

# Flatten the embeddings: each input becomes a 1D array of shape (13 * 786,)
X_train_flat = train_feat_X.reshape(train_feat_X.shape[0], -1)
X_valid_flat = valid_feat_X.reshape(valid_feat_X.shape[0], -1)
X_test_flat = test_feat_X.reshape(test_feat_X.shape[0], -1)

# Apply PCA for dimensionality reduction
pca = PCA(n_components=90)
X_train_pca = pca.fit_transform(X_train_flat)
X_valid_pca = pca.transform(X_valid_flat)
X_test_pca = pca.transform(X_test_flat)

# Initialize the model
log_reg = LogisticRegression(max_iter=1000)

# Train the model on the PCA-transformed features
log_reg.fit(X_train_pca, train_feat_Y)

# Make predictions on the test set
test_predictions = log_reg.predict(X_test_pca)

# Save predictions to a .txt file
with open('pred_deepfeat.txt', 'w') as f:
    for prediction in test_predictions:
        f.write(f"{prediction}\n")

print("Test predictions saved to 'pred_deepfeat.txt'.")

#DATA-SET-2

# Load text sequence dataset
train_seq_df = pd.read_csv('datasets/train/train_text_seq.csv')
train_seq_X = train_seq_df['input_str'].tolist()
train_seq_Y = train_seq_df['label'].tolist()

valid_seq_df = pd.read_csv('datasets/valid/valid_text_seq.csv')
valid_seq_X = valid_seq_df['input_str'].tolist()
valid_seq_Y = valid_seq_df['label'].tolist()

test_seq_X = pd.read_csv('datasets/test/test_text_seq.csv')['input_str'].tolist()

# Display dataset sizes
print(f"Train dataset size: {len(train_seq_X)} samples")
print(f"Valid dataset size: {len(valid_seq_X)} samples")
print(f"Test dataset size: {len(test_seq_X)} samples")

# Convert data to NumPy arrays for processing
train_seq_X = np.array(train_seq_X)
valid_seq_X = np.array(valid_seq_X)
test_seq_X = np.array(test_seq_X)

# Convert labels to NumPy arrays
train_seq_Y = np.array(train_seq_Y)
valid_seq_Y = np.array(valid_seq_Y)

# Flatten character sequences into a single string for character analysis
all_characters = ''.join(train_seq_X.flatten())
unique_characters = np.unique(list(all_characters))

# Display unique characters
print(f"Unique characters in dataset: {unique_characters}")
print(f"Total number of unique characters: {len(unique_characters)}")

# Create a mapping from characters to indices
char_to_index = {char: idx for idx, char in enumerate([f"{i:02d}" for i in range(100)])}
num_classes = len(char_to_index)

# Define a function to generate a one-hot count matrix for sequences
def one_hot_encode_sequence(seq, max_len=50):
    matrix = np.zeros((max_len - 1, num_classes))  # Initialize matrix of zeros
    for i in range(max_len - 1):
        char_pair = seq[i:i + 2]  # Extract overlapping pairs
        if char_pair in char_to_index:
            index = char_to_index[char_pair]
            matrix[i, index] = 1  # Apply one-hot encoding
    return matrix.flatten()

# Prepare training, validation, and test datasets
X_train = np.array([one_hot_encode_sequence(seq) for seq in train_seq_X])
X_valid = np.array([one_hot_encode_sequence(seq) for seq in valid_seq_X])
X_test = np.array([one_hot_encode_sequence(seq) for seq in test_seq_X])

# Display dataset shapes after transformation
print(f"X_train shape: {X_train.shape}")
print(f"X_valid shape: {X_valid.shape}")
print(f"X_test shape: {X_test.shape}")

# Reshape input data for the CNN
X_train = X_train.reshape((X_train.shape[0], 49, 100))
X_valid = X_valid.reshape((X_valid.shape[0], 49, 100))
X_test = X_test.reshape((X_test.shape[0], 49, 100))


# Build a CNN model with fewer parameters
model = Sequential()
model.add(Conv1D(filters=16, kernel_size=3, activation='relu', input_shape=(49, 100)))  # Reduced filters
model.add(MaxPooling1D(pool_size=2))
model.add(Dropout(0.2))

model.add(Conv1D(filters=32, kernel_size=3, activation='relu'))  # Reduced filters
model.add(MaxPooling1D(pool_size=2))
model.add(Dropout(0.2))

model.add(Flatten())
model.add(Dense(8, activation='relu'))  # Reduced number of neurons in Dense layer
model.add(Dropout(0.3))
model.add(Dense(1, activation='sigmoid'))  # Output layer for binary classification

# Compile the model
model.compile(optimizer=Adam(learning_rate=0.001), loss='binary_crossentropy', metrics=['accuracy'])  # Lower learning rate

# Train the model
history = model.fit(X_train, train_seq_Y, epochs=30, batch_size=32, validation_data=(X_valid, valid_seq_Y))

test_predictions = (model.predict(X_test) > 0.5).astype("int32")

# Convert predictions to a list of integers
test_predictions = test_predictions.flatten().tolist()

# Save predictions to a file
with open('pred_textseq.txt', 'w') as f:
    for pred in test_predictions:
        f.write(f"{pred}\n")

print("Test predictions saved to pred_textseq.txt")


# TASK -2 starts 
# -------------------------------------------
# Load and Process Emoticon Dataset
# -------------------------------------------
train_emoticon_df = pd.read_csv('datasets/train/train_emoticon.csv')
valid_emoticon_df = pd.read_csv('datasets/valid/valid_emoticon.csv')
test_emoticon_df = pd.read_csv('datasets/test/test_emoticon.csv')  # Test emoticon data

train_emoticon_X = train_emoticon_df['input_emoticon'].apply(lambda x: list(x)).tolist()
valid_emoticon_X = valid_emoticon_df['input_emoticon'].apply(lambda x: list(x)).tolist()
test_emoticon_X = test_emoticon_df['input_emoticon'].apply(lambda x: list(x)).tolist()

train_emoticon_Y = train_emoticon_df['label']
valid_emoticon_Y = valid_emoticon_df['label']

# Map emoticons to integers
all_emoticons = set([emoticon for sublist in train_emoticon_X + valid_emoticon_X + test_emoticon_X for emoticon in sublist])
emoticon_to_int = {emoticon: idx + 1 for idx, emoticon in enumerate(sorted(all_emoticons))}

# Convert emoticons to integer sequences
def convert_to_int_sequence(emoticon_sequence):
    return [emoticon_to_int[emoticon] for emoticon in emoticon_sequence]

train_emoticon_X_int = [convert_to_int_sequence(emoticons) for emoticons in train_emoticon_X]
valid_emoticon_X_int = [convert_to_int_sequence(emoticons) for emoticons in valid_emoticon_X]
test_emoticon_X_int = [convert_to_int_sequence(emoticons) for emoticons in test_emoticon_X]

# Pad sequences to length 13
train_emoticon_X_padded = pad_sequences(train_emoticon_X_int, maxlen=13, padding='post', truncating='post')
valid_emoticon_X_padded = pad_sequences(valid_emoticon_X_int, maxlen=13, padding='post', truncating='post')
test_emoticon_X_padded = pad_sequences(test_emoticon_X_int, maxlen=13, padding='post', truncating='post')

# -------------------------------------------
# Load and Process Deep Feature Dataset
# -------------------------------------------
train_feat = np.load('train_feature.npz', allow_pickle=True)
valid_feat = np.load('valid_feature.npz', allow_pickle=True)
test_feat = np.load('test_feature.npz', allow_pickle=True)  # Test deep features

train_feat_X = train_feat['features']  # Train features from deep features
valid_feat_X = valid_feat['features']  # Validation features from deep features
test_feat_X = test_feat['features']    # Test features from deep features

# Flatten the embeddings (13x786) to 1D
X_train_flat = train_feat_X.reshape(train_feat_X.shape[0], -1)
X_valid_flat = valid_feat_X.reshape(valid_feat_X.shape[0], -1)
X_test_flat = test_feat_X.reshape(test_feat_X.shape[0], -1)

# -------------------------------------------
# Load and Process Trigram Dataset
# -------------------------------------------
train_seq_df = pd.read_csv("datasets/train/train_text_seq.csv")
valid_seq_df = pd.read_csv("datasets/valid/valid_text_seq.csv")
test_seq_df = pd.read_csv("datasets/test/test_text_seq.csv")  # Test trigram data

train_seq_X = train_seq_df['input_str'].tolist()
valid_seq_X = valid_seq_df['input_str'].tolist()
test_seq_X = test_seq_df['input_str'].tolist()

# Trigram mapping and encoding
unique_trigrams = [f"{i:03d}" for i in range(1000)]
trigram_to_index = {trigram: idx for idx, trigram in enumerate(unique_trigrams)}

def one_hot_count_matrix_trigram(seq, max_len=50):
    matrix = np.zeros((max_len - 2, len(unique_trigrams)))
    for i in range(0, max_len - 2):
        trigram = seq[i:i + 3]
        if trigram in trigram_to_index:
            index = trigram_to_index[trigram]
            matrix[i, index] = 1
    return matrix

# Convert sequences to trigram one-hot encoded matrices
X_train_trigram = np.array([one_hot_count_matrix_trigram(seq) for seq in train_seq_X])
X_valid_trigram = np.array([one_hot_count_matrix_trigram(seq) for seq in valid_seq_X])
X_test_trigram = np.array([one_hot_count_matrix_trigram(seq) for seq in test_seq_X])

# Flatten the trigram matrices
X_train_trigram_flat = X_train_trigram.reshape(X_train_trigram.shape[0], -1)
X_valid_trigram_flat = X_valid_trigram.reshape(X_valid_trigram.shape[0], -1)
X_test_trigram_flat = X_test_trigram.reshape(X_test_trigram.shape[0], -1)

# -------------------------------------------
# Concatenate the Datasets
# -------------------------------------------
# Combine emoticon, deep feature, and trigram features
X_train_combined = np.concatenate((train_emoticon_X_padded, X_train_flat, X_train_trigram_flat), axis=1)
X_valid_combined = np.concatenate((valid_emoticon_X_padded, X_valid_flat, X_valid_trigram_flat), axis=1)
X_test_combined = np.concatenate((test_emoticon_X_padded, X_test_flat, X_test_trigram_flat), axis=1)

print(f"Combined Train Shape: {X_train_combined.shape}")
print(f"Combined Valid Shape: {X_valid_combined.shape}")
print(f"Combined Test Shape: {X_test_combined.shape}")

# -------------------------------------------
# Apply PCA for Dimensionality Reduction
# -------------------------------------------
n_components = 360  # Number of components to reduce to
pca = PCA(n_components=n_components)
X_train_pca = pca.fit_transform(X_train_combined)
X_valid_pca = pca.transform(X_valid_combined)
X_test_pca = pca.transform(X_test_combined)

print(f"After PCA, Train Shape: {X_train_pca.shape}")
print(f"After PCA, Valid Shape: {X_valid_pca.shape}")
print(f"After PCA, Test Shape: {X_test_pca.shape}")

# -------------------------------------------
# Logistic Regression Model and Accuracy Plotting
# -------------------------------------------
log_reg = LogisticRegression(max_iter=1200)

percentages = [1.0]  # 20%, 40%, 60%, 80%, 100% of training data
accuracies = []

for pct in percentages:
    split_idx = int(pct * len(X_train_pca))

    # Train the model with the subset of training data
    log_reg.fit(X_train_pca[:split_idx], train_emoticon_Y[:split_idx])

    # Predict on the validation set
    valid_pred = log_reg.predict(X_valid_pca)




# -------------------------------------------
# Make Predictions on Test Set and Save to CSV
# -------------------------------------------
# Make predictions on the test set
test_predictions = log_reg.predict(X_test_pca)

# Save predictions to a .txt file
with open('pred_combined.txt', 'w') as f:
    for prediction in test_predictions:
        f.write(f"{prediction}\n")

print("Test predictions saved to 'pred_combined.txt'.")
