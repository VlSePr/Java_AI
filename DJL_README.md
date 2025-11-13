# Java AI Project with Deep Java Library (DJL)

This project demonstrates how to use Deep Java Library (DJL) for machine learning in Java 21.

## 🚀 What's Included

- **Java 21 LTS**: Latest long-term support version of Java
- **Deep Java Library (DJL)**: Modern ML framework for Java
- **PyTorch Backend**: Neural network computation engine
- **Pre-trained Models**: Access to model zoo
- **Computer Vision**: Image processing capabilities

## 📦 Dependencies

The project includes the following DJL components:

- **ai.djl:api** - Core DJL API
- **ai.djl.pytorch:pytorch-engine** - PyTorch backend
- **ai.djl.pytorch:pytorch-native-cpu** - CPU-optimized PyTorch
- **ai.djl:model-zoo** - Pre-trained models
- **ai.djl:basicdataset** - Data handling utilities
- **ai.djl:opencv** - Computer vision support

## Running the Examples

### Main Application (Recommended)
Run the complete Java AI application with all demos and verification tests:
```bash
mvn compile exec:java -Dexec.mainClass="com.javaai.JavaAIApplication"
```

### Advanced ML Examples  
Run advanced examples with pre-trained models:
```bash
mvn compile exec:java -Dexec.mainClass="com.javaai.MLExamples"
```

### Run Tests
```bash
mvn test
```

## 🧠 What You Can Do with DJL

### 1. **Computer Vision**
- Image Classification
- Object Detection
- Face Recognition
- Semantic Segmentation
- Style Transfer

### 2. **Natural Language Processing**
- Sentiment Analysis
- Question Answering
- Text Classification
- Named Entity Recognition
- Machine Translation

### 3. **Time Series & Tabular Data**
- Regression Analysis
- Classification
- Anomaly Detection
- Forecasting

### 4. **Custom Models**
- Build your own neural networks
- Train from scratch
- Transfer learning
- Model fine-tuning

## 📊 Example Code Snippets

### Basic Tensor Operations
```java
try (NDManager manager = NDManager.newBaseManager()) {
    NDArray array1 = manager.create(new float[][]{{1, 2}, {3, 4}});
    NDArray array2 = manager.create(new float[][]{{5, 6}, {7, 8}});
    
    NDArray sum = array1.add(array2);
    NDArray product = array1.matMul(array2);
    
    System.out.println("Sum: " + sum);
    System.out.println("Matrix multiplication: " + product);
}
```

### Creating a Neural Network
```java
SequentialBlock net = new SequentialBlock();
net.add(Linear.builder().setUnits(128).build());
net.add(Activation.reluBlock());
net.add(Linear.builder().setUnits(64).build());
net.add(Activation.reluBlock());
net.add(Linear.builder().setUnits(10).build());
```

### Loading Pre-trained Models
```java
Criteria<Image, Classifications> criteria = Criteria.builder()
        .optApplication(Application.CV.IMAGE_CLASSIFICATION)
        .setTypes(Image.class, Classifications.class)
        .optFilter("dataset", "imagenet")
        .build();

try (ZooModel<Image, Classifications> model = criteria.loadModel()) {
    // Use the model for predictions
}
```

## 🔧 Development Tips

### Memory Management
- Always use `try-with-resources` for `NDManager` and `NDArray`
- Close resources properly to avoid memory leaks
- Use `.close()` explicitly when needed

### Performance
- Use GPU if available: `Device.gpu()`
- Batch operations for better performance
- Pre-allocate arrays when possible

### Debugging
- Use `.getShape()` to check tensor dimensions
- Print intermediate results during development
- Use logging for training progress

## 🌐 Available Backends

DJL supports multiple backends:

- **PyTorch** (default in this project)
- **TensorFlow**
- **Apache MXNet**
- **ONNX Runtime**
- **PaddlePaddle**
- **XGBoost**
- **LightGBM**

## 📚 Learning Resources

### Official Documentation
- [DJL Website](https://djl.ai/)
- [DJL Examples](https://github.com/deepjavalibrary/djl/tree/master/examples)
- [DJL Tutorials](https://github.com/deepjavalibrary/djl/tree/master/jupyter)

### Tutorials
- [Getting Started with DJL](https://djl.ai/docs/get_started.html)
- [Building Your First Neural Network](https://djl.ai/docs/tutorials/create_your_first_network.html)
- [Image Classification Tutorial](https://djl.ai/docs/tutorials/image_classification_with_your_own_dataset.html)

## 🚨 Common Issues & Solutions

### Model Download Issues
- **Problem**: Models fail to download
- **Solution**: Ensure internet connectivity and try again. Models are cached after first download.

### Memory Issues
- **Problem**: OutOfMemoryError
- **Solution**: Increase JVM heap size: `-Xmx4g` or use smaller batch sizes

### GPU Not Detected
- **Problem**: GPU not being used
- **Solution**: Install CUDA-compatible PyTorch native library or use CPU version

## 🔮 Next Steps

1. **Explore Pre-trained Models**: Try different models from the model zoo
2. **Custom Datasets**: Load your own data for training
3. **Transfer Learning**: Fine-tune pre-trained models
4. **Production Deployment**: Learn about model serving with DJL Serving
5. **Advanced Features**: Explore distributed training and model optimization

## 🤝 Contributing

This is a learning project. Feel free to:
- Add new examples
- Improve documentation
- Report issues
- Suggest new features

Happy machine learning with Java! 🎉