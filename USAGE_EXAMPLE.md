# ImageClassification Usage Example

This document shows how to use the `ImageClassification` class with your custom training dataset.

## Quick Start

### 1. Build the Model

```java
import com.javaai.ImageClassification;
import ai.djl.Model;
import ai.djl.ndarray.types.Shape;

// For RGB images with 10 classes
Model model = ImageClassification.buildCNN(3, 10);

// Initialize with your input shape (batch_size, channels, height, width)
Shape inputShape = new Shape(32, 3, 64, 64); // batch=32, RGB, 64x64 images
ImageClassification.initializeModel(model, inputShape);
```

### 2. Create Training Configuration

```java
import ai.djl.training.TrainingConfig;

TrainingConfig config = ImageClassification.createTrainingConfig();
// This sets up:
// - Loss: Softmax Cross Entropy
// - Optimizer: Adam (learning rate = 0.001)
// - Metric: Accuracy
```

### 3. Train with Your Dataset

```java
import ai.djl.training.Trainer;
import ai.djl.training.dataset.Dataset;
import ai.djl.training.EasyTrain;

try (Trainer trainer = model.newTrainer(config)) {
    trainer.initialize(inputShape);
    
    // Load your custom dataset
    // Dataset dataset = new YourCustomDataset(...);
    
    // Training loop
    for (int epoch = 0; epoch < numEpochs; epoch++) {
        for (Batch batch : trainer.iterateDataset(dataset)) {
            EasyTrain.trainBatch(trainer, batch);
            trainer.step();
            batch.close();
        }
        
        // Validate/log metrics as needed
    }
}
```

### 4. Make Predictions

```java
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;

try (NDManager manager = NDManager.newBaseManager()) {
    // Your input image (batch_size, channels, height, width)
    NDArray input = manager.create(...); // Load your image data
    
    // Get predictions
    NDArray output = ImageClassification.predict(model, input);
    
    // Apply softmax to get probabilities
    NDArray probabilities = output.softmax(-1);
    
    // Get predicted class
    long predictedClass = probabilities.argMax(-1).getLong();
}
```

### 5. Save and Load Model

```java
// Save trained model
model.save(Paths.get("models"), "my-image-classifier");

// Load trained model
Model loadedModel = Model.newInstance("my-image-classifier");
loadedModel.load(Paths.get("models"));
```

## Model Architecture

The CNN has the following architecture:

```
Input (channels × height × width)
    ↓
Block 1: Conv(32) → ReLU → Conv(32) → ReLU → MaxPool → Dropout(0.25)
    ↓
Block 2: Conv(64) → ReLU → Conv(64) → ReLU → MaxPool → Dropout(0.25)
    ↓
Block 3: Conv(128) → ReLU → MaxPool
    ↓
Flatten
    ↓
FC(512) → ReLU → Dropout(0.5)
    ↓
FC(256) → ReLU → Dropout(0.5)
    ↓
FC(numClasses)
    ↓
Output (logits)
```

## Common Use Cases

### Grayscale Images (MNIST-style)
```java
Model model = ImageClassification.buildCNN(1, 10);  // 1 channel, 10 classes
Shape inputShape = new Shape(32, 1, 28, 28);        // 28×28 grayscale
```

### RGB Images (CIFAR-10 style)
```java
Model model = ImageClassification.buildCNN(3, 10);  // 3 channels, 10 classes
Shape inputShape = new Shape(32, 3, 32, 32);        // 32×32 RGB
```

### Custom Image Size
```java
Model model = ImageClassification.buildCNN(3, 100); // 100 classes
Shape inputShape = new Shape(16, 3, 224, 224);      // 224×224 RGB
```

## Tips

1. **Batch Size**: Start with 32 or 64, adjust based on your GPU/CPU memory
2. **Learning Rate**: Default is 0.001, decrease if training is unstable
3. **Dropout**: The model uses dropout (0.25 and 0.5) to prevent overfitting
4. **Input Size**: Ensure images are properly resized to match your input shape
5. **Normalization**: Consider normalizing pixel values to [0, 1] or [-1, 1]
