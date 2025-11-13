package com.javaai;

import ai.djl.Device;
import ai.djl.Model;
import ai.djl.inference.Predictor;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.Shape;
import ai.djl.nn.Activation;
import ai.djl.nn.Blocks;
import ai.djl.nn.SequentialBlock;
import ai.djl.nn.convolutional.Conv2d;
import ai.djl.nn.core.Linear;
import ai.djl.nn.norm.Dropout;
import ai.djl.nn.pooling.Pool;
import ai.djl.training.DefaultTrainingConfig;
import ai.djl.training.TrainingConfig;
import ai.djl.training.evaluator.Accuracy;
import ai.djl.training.listener.TrainingListener;
import ai.djl.training.loss.Loss;
import ai.djl.training.optimizer.Optimizer;
import ai.djl.training.tracker.Tracker;
import ai.djl.translate.NoopTranslator;
import ai.djl.translate.TranslateException;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * Image Classification Neural Network Builder using DJL.
 * 
 * This class provides a modern CNN architecture with dropout regularization
 * for image classification tasks. The model can be used with custom datasets
 * for training and inference.
 */
public class ImageClassification {

    private static final Logger logger = LoggerFactory.getLogger(ImageClassification.class);

    /**
     * Builds a modern CNN with Dropout regularization.
     * 
     * Architecture:
     * - Block 1: 2x Conv(32 filters, 3x3) -> MaxPool -> Dropout(0.25)
     * - Block 2: 2x Conv(64 filters, 3x3) -> MaxPool -> Dropout(0.25)
     * - Block 3: Conv(128 filters, 3x3) -> MaxPool
     * - Flatten
     * - FC(512) -> Dropout(0.5)
     * - FC(256) -> Dropout(0.5)
     * - FC(numClasses)
     * 
     * @param inputChannels Number of input channels (1 for grayscale, 3 for RGB)
     * @param numClasses    Number of output classes
     * @return Configured Model ready for initialization and training
     */
    public static Model buildCNN(int inputChannels, int numClasses) {
        Model model = Model.newInstance("modern-cnn");

        SequentialBlock block = new SequentialBlock();

        // Block 1: 32 filters
        block.add(Conv2d.builder()
                .setKernelShape(new Shape(3, 3))
                .optPadding(new Shape(1, 1))
                .setFilters(32)
                .build());
        block.add(Activation::relu);
        block.add(Conv2d.builder()
                .setKernelShape(new Shape(3, 3))
                .optPadding(new Shape(1, 1))
                .setFilters(32)
                .build());
        block.add(Activation::relu);
        block.add(Pool.maxPool2dBlock(new Shape(2, 2), new Shape(2, 2)));
        block.add(Dropout.builder().optRate(0.25f).build());

        // Block 2: 64 filters
        block.add(Conv2d.builder()
                .setKernelShape(new Shape(3, 3))
                .optPadding(new Shape(1, 1))
                .setFilters(64)
                .build());
        block.add(Activation::relu);
        block.add(Conv2d.builder()
                .setKernelShape(new Shape(3, 3))
                .optPadding(new Shape(1, 1))
                .setFilters(64)
                .build());
        block.add(Activation::relu);
        block.add(Pool.maxPool2dBlock(new Shape(2, 2), new Shape(2, 2)));
        block.add(Dropout.builder().optRate(0.25f).build());

        // Block 3: 128 filters
        block.add(Conv2d.builder()
                .setKernelShape(new Shape(3, 3))
                .optPadding(new Shape(1, 1))
                .setFilters(128)
                .build());
        block.add(Activation::relu);
        block.add(Pool.maxPool2dBlock(new Shape(2, 2), new Shape(2, 2)));

        // Flatten and Dense layers
        block.add(Blocks.batchFlattenBlock());
        block.add(Linear.builder().setUnits(512).build());
        block.add(Activation::relu);
        block.add(Dropout.builder().optRate(0.5f).build());

        block.add(Linear.builder().setUnits(256).build());
        block.add(Activation::relu);
        block.add(Dropout.builder().optRate(0.5f).build());

        // Output layer
        block.add(Linear.builder().setUnits(numClasses).build());

        model.setBlock(block);

        logger.info("Built CNN with dropout regularization for {} channels and {} classes",
                inputChannels, numClasses);
        logger.info("Model parameters amount - {}", model.getBlock().getParameters().size());
        return model;
    }

    /**
     * Creates a training configuration for the neural network.
     * Configures loss function, optimizer, and metrics.
     * Automatically detects and uses GPU if available, otherwise falls back to CPU.
     * 
     * @return TrainingConfig with Adam optimizer and accuracy metric
     */
    public static TrainingConfig createTrainingConfig() {
        // Try to use GPU if available, otherwise fall back to CPU
        Device device;
        try {
            // Check if GPU is available by trying to create a GPU device
            device = Device.gpu();
            // Test if GPU is actually accessible
            try (NDManager testManager = NDManager.newBaseManager(device)) {
                testManager.create(new float[] { 1.0f });
                logger.info("GPU detected and accessible - using GPU for training");
            }
        } catch (Exception e) {
            // Fall back to CPU if GPU is not available
            device = Device.cpu();
            logger.info("No GPU available - using CPU for training");
        }

        return new DefaultTrainingConfig(Loss.softmaxCrossEntropyLoss())
                .optOptimizer(
                        Optimizer.adam()
                                .optLearningRateTracker(Tracker.fixed(0.001f))
                                .build())
                .optDevices(new Device[] { device })
                .addEvaluator(new Accuracy())
                .addTrainingListeners(TrainingListener.Defaults.logging());
    }

    /**
     * Initializes the model with the specified input shape.
     * Must be called before training or inference.
     * 
     * @param model      The model to initialize
     * @param inputShape Input shape (batch_size, channels, height, width)
     */
    public static void initializeModel(Model model, Shape inputShape) {
        try (NDManager manager = NDManager.newBaseManager()) {
            model.getBlock().initialize(manager, ai.djl.ndarray.types.DataType.FLOAT32, inputShape);
            logger.info("Model initialized with input shape: {}", inputShape);
        }
    }

    /**
     * Makes predictions with the trained model.
     * 
     * @param model The trained model
     * @param input Input NDArray (batch_size, channels, height, width)
     * @return Prediction output (logits)
     */
    public static NDArray predict(Model model, NDArray input) {
        try (Predictor<NDList, NDList> predictor = model.newPredictor(new NoopTranslator())) {
            NDList output = predictor.predict(new NDList(input));
            return output.singletonOrThrow();
        } catch (TranslateException e) {
            logger.error("Error during prediction", e);
            return null;
        }
    }

    /**
     * Builds a dynamic CNN that adapts to any image size using Global Average
     * Pooling.
     * 
     * Architecture automatically scales based on image size:
     * - Calculates optimal number of conv blocks to reach ~8x8 spatial dimension
     * - Progressive filters: 32 → 64 → 128 → 256 → 512 (capped at 512)
     * - Each block: 2×Conv(3×3) → ReLU → MaxPool(2×2) → Dropout(0.25)
     * - Global Average Pooling to make architecture input-size independent
     * - Single FC layer to output classes
     * 
     * @param imageSize     Input image size (must be square and between 32-512)
     * @param inputChannels Number of input channels (1 for grayscale, 3 for RGB)
     * @param numClasses    Number of output classes
     * @return Configured Model with detailed logging of architecture
     * @throws IllegalArgumentException if imageSize is not in valid range
     */
    public static Model buildDynamicCNN(int imageSize, int inputChannels, int numClasses) {
        // Validate image size
        if (imageSize < 32 || imageSize > 512) {
            throw new IllegalArgumentException(
                    "Image size must be between 32 and 512. Got: " + imageSize);
        }
        if ((imageSize & (imageSize - 1)) != 0) {
            logger.warn("Image size {} is not a power of 2. This may result in non-standard spatial dimensions.",
                    imageSize);
        }

        Model model = Model.newInstance("dynamic-cnn-" + imageSize);

        // Calculate optimal number of conv blocks
        int numBlocks = calculateNumBlocks(imageSize);

        // Calculate filter progression (32, 64, 128, 256, 512 - capped at 512)
        int[] filters = new int[numBlocks];
        for (int i = 0; i < numBlocks; i++) {
            filters[i] = Math.min(32 * (int) Math.pow(2, i), 512);
        }

        logger.info("\n🏗️  Building Dynamic CNN for {}×{} images...", imageSize, imageSize);
        logger.info("📐 Architecture Design:");
        logger.info("   - Input: {}×{}×{}", imageSize, imageSize, inputChannels);
        logger.info("   - Number of Conv Blocks: {}", numBlocks);
        logger.info("   - Progressive Filters: {}", java.util.Arrays.toString(filters));
        logger.info("   - Pooling Strategy: Global Average Pooling");
        logger.info("   - Output Classes: {}", numClasses);

        SequentialBlock block = new SequentialBlock();

        // Build convolutional blocks
        int currentSize = imageSize;
        System.out.println("\n🔨 Layer-by-Layer Construction:");

        for (int i = 0; i < numBlocks; i++) {
            int filterCount = filters[i];
            int inputSize = currentSize;

            System.out.printf("   ├─ Block %d: %d filters%n", i + 1, filterCount);
            System.out.printf("   │  ├─ Input:  %d×%d×%s%n",
                    inputSize, inputSize, (i == 0 ? String.valueOf(inputChannels) : String.valueOf(filters[i - 1])));

            // First Conv layer in block
            block.add(Conv2d.builder()
                    .setKernelShape(new Shape(3, 3))
                    .optPadding(new Shape(1, 1))
                    .setFilters(filterCount)
                    .build());
            block.add(Activation::relu);
            System.out.printf("   │  ├─ Conv2d(%d, 3×3, pad=1) → %d×%d×%d%n",
                    filterCount, inputSize, inputSize, filterCount);
            System.out.printf("   │  ├─ ReLU → %d×%d×%d%n", inputSize, inputSize, filterCount);

            // Second Conv layer in block
            block.add(Conv2d.builder()
                    .setKernelShape(new Shape(3, 3))
                    .optPadding(new Shape(1, 1))
                    .setFilters(filterCount)
                    .build());
            block.add(Activation::relu);
            System.out.printf("   │  ├─ Conv2d(%d, 3×3, pad=1) → %d×%d×%d%n",
                    filterCount, inputSize, inputSize, filterCount);
            System.out.printf("   │  ├─ ReLU → %d×%d×%d%n", inputSize, inputSize, filterCount);

            // MaxPooling
            block.add(Pool.maxPool2dBlock(new Shape(2, 2), new Shape(2, 2)));
            currentSize = currentSize / 2;
            System.out.printf("   │  ├─ MaxPool(2×2) → %d×%d×%d%n", currentSize, currentSize, filterCount);

            // Dropout (except for the last block)
            if (i < numBlocks - 1) {
                block.add(Dropout.builder().optRate(0.25f).build());
                System.out.printf("   │  └─ Dropout(0.25) → %d×%d×%d%n", currentSize, currentSize, filterCount);
            } else {
                System.out.printf("   │  └─ Output: %d×%d×%d%n", currentSize, currentSize, filterCount);
            }
        }

        // Global Average Pooling - reduces each feature map to a single value
        int lastFilterCount = filters[numBlocks - 1];
        System.out.printf("   ├─ Global Average Pooling → %d%n", lastFilterCount);
        block.add(Pool.globalAvgPool2dBlock());

        // Flatten (after GAP, this just removes spatial dimensions)
        block.add(Blocks.batchFlattenBlock());

        // Final FC layer to output classes
        block.add(Linear.builder().setUnits(numClasses).build());
        System.out.printf("   └─ FC(%d) → %d%n", numClasses, numClasses);

        model.setBlock(block);

        logger.info("\n📊 Model Statistics:");
        logger.info("   - Total Parameters: {}", model.getBlock().getParameters().size());
        logger.info("   - Conv Layers: {}", numBlocks * 2);
        logger.info("   - FC Layers: 1");
        logger.info("   - Final Spatial Dimension: {}×{}", currentSize, currentSize);

        return model;
    }

    /**
     * Calculates the optimal number of convolutional blocks based on image size.
     * Goal is to reduce spatial dimensions to approximately 8×8 before global
     * pooling.
     * 
     * @param imageSize Input image size (width or height)
     * @return Number of conv blocks (each with 2×2 max pooling)
     */
    private static int calculateNumBlocks(int imageSize) {
        // Each block reduces size by 2 (due to 2×2 max pooling)
        // We want to reach approximately 8×8 or smaller
        // Formula: numBlocks = log2(imageSize) - 3
        // Examples:
        // - 32×32: log2(32) - 3 = 5 - 3 = 2 blocks → 32→16→8
        // - 64×64: log2(64) - 3 = 6 - 3 = 3 blocks → 64→32→16→8
        // - 128×128: log2(128) - 3 = 7 - 3 = 4 blocks → 128→64→32→16→8
        // - 256×256: log2(256) - 3 = 8 - 3 = 5 blocks → 256→128→64→32→16→8
        int blocks = (int) (Math.log(imageSize) / Math.log(2)) - 3;

        // Ensure at least 2 blocks and at most 6 blocks
        return Math.max(2, Math.min(blocks, 6));
    }
}
