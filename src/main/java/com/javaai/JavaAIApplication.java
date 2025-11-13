package com.javaai;

import ai.djl.Model;
import ai.djl.ModelException;
import ai.djl.inference.Predictor;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.Shape;
import ai.djl.training.Trainer;
import ai.djl.training.TrainingConfig;
import ai.djl.training.EasyTrain;
import ai.djl.translate.NoopTranslator;
import ai.djl.translate.TranslateException;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import com.google.gson.Gson;
import com.google.gson.GsonBuilder;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.net.URI;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.charset.StandardCharsets;
import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Main class for the Java AI Project with Deep Java Library.
 * This is the single entry point for the application.
 */
public class JavaAIApplication {
    private static final Logger logger = LoggerFactory.getLogger(JavaAIApplication.class);

    public static void main(String[] args) {
        logger.info("Java AI Project with DJL started!");

        System.out.println("🚀 Java AI Project - Deep Java Library (DJL) Demo");
        System.out.println("Java Version: " + System.getProperty("java.version"));

        // Check command line arguments
        if (args.length == 0 || args[0].equalsIgnoreCase("--help") || args[0].equalsIgnoreCase("-h")) {
            showHelp();
            return;
        }

        String command = args[0].toLowerCase();

        try {
            switch (command) {
                case "train":
                    trainModel();
                    break;
                case "traindynamic":
                    if (args.length < 2) {
                        System.out.println("Usage: trainDynamic <image-size>");
                        System.out.println("Example: trainDynamic 128");
                        System.out.println(
                                "Supported sizes: 32-512 (powers of 2 recommended: 32, 64, 128, 224, 256, 512)");
                        return;
                    }
                    try {
                        int imageSize = Integer.parseInt(args[1]);
                        trainDynamicModel(imageSize);
                    } catch (NumberFormatException e) {
                        System.err.println("❌ Error: Image size must be a valid integer");
                        logger.error("Invalid image size argument: {}", args[1]);
                    }
                    break;
                case "predict":
                    if (args.length < 2) {
                        System.out.println("Usage: predict <image-path-or-url>");
                        System.out.println("Example (local): predict Data/dogs-vs-cats/test1/cat.123.jpg");
                        System.out.println("Example (URL):   predict https://example.com/cat.jpg");
                        return;
                    }
                    predictImage(args[1]);
                    break;
                default:
                    logger.warn("Unknown command: {}", command);
                    System.out.println("❌ Unknown command: " + command);
                    System.out.println();
                    showHelp();
                    break;
            }
        } catch (Exception e) {
            logger.error("Error executing command: {}", command, e);
        }
    }

    /**
     * Displays help information about available commands.
     */
    private static void showHelp() {
        System.out.println();
        System.out.println("═══════════════════════════════════════════════════════════════════════");
        System.out.println("  Java AI Project - Dogs vs Cats Image Classifier");
        System.out.println("  Using Deep Java Library (DJL) with PyTorch Backend");
        System.out.println("═══════════════════════════════════════════════════════════════════════");
        System.out.println();
        System.out.println("USAGE:");
        System.out.println("  mvn exec:java -Dexec.args=\"<command> [arguments]\"");
        System.out.println("  OR use the PowerShell helper:");
        System.out.println("  .\\run.ps1 -Command <command> [-ImagePath <path>]");
        System.out.println();
        System.out.println("COMMANDS:");
        System.out.println();
        System.out.println("  --help, -h");
        System.out.println("      Display this help message");
        System.out.println();
        System.out.println("  train");
        System.out.println("      Train the static CNN model on Dogs vs Cats dataset (64x64 images)");
        System.out.println("      Model saved as: models/dogs-vs-cats-cnn-XXXX.params");
        System.out.println();
        System.out.println("      PowerShell: .\\run.ps1 -Command train");
        System.out.println("      Maven:      mvn exec:java -Dexec.args=\"train\"");
        System.out.println();
        System.out.println("  trainDynamic <size>");
        System.out.println("      Train a dynamic CNN model with custom image size (32-512)");
        System.out.println("      The architecture automatically adapts to the image size");
        System.out.println("      Model saved as: models/dogs-vs-cats-cnn-<size>x<size>-XXXX.params");
        System.out.println();
        System.out.println("      Arguments:");
        System.out.println("        <size>  - Image dimension (width and height)");
        System.out.println("                  Supported: 32-512");
        System.out.println("                  Recommended: 32, 64, 128, 224, 256, 512 (powers of 2)");
        System.out.println();
        System.out.println("      PowerShell: .\\run.ps1 -Command trainDynamic -ImagePath \"128\"");
        System.out.println("      Maven:      mvn exec:java -Dexec.args=\"trainDynamic 128\"");
        System.out.println();
        System.out.println("  predict <image>");
        System.out.println("      Classify a single image as cat or dog");
        System.out.println("      Automatically loads the most recent trained model");
        System.out.println("      Supports both local file paths and URLs");
        System.out.println();
        System.out.println("      Arguments:");
        System.out.println("        <image> - Path to image file or URL");
        System.out.println();
        System.out.println("      PowerShell: .\\run.ps1 -Command predict -ImagePath \"path/to/image.jpg\"");
        System.out.println("      PowerShell: .\\run.ps1 -Command predict -ImagePath \"https://example.com/cat.jpg\"");
        System.out.println("      Maven:      mvn exec:java -Dexec.args=\"predict path/to/image.jpg\"");
        System.out.println();
        System.out.println("EXAMPLES:");
        System.out.println();
        System.out.println("  # Train with 64x64 images (static model)");
        System.out.println("  .\\run.ps1 -Command train");
        System.out.println();
        System.out.println("  # Train with 128x128 images (dynamic model)");
        System.out.println("  .\\run.ps1 -Command trainDynamic -ImagePath \"128\"");
        System.out.println();
        System.out.println("  # Train with ImageNet-style 224x224 images");
        System.out.println("  .\\run.ps1 -Command trainDynamic -ImagePath \"224\"");
        System.out.println();
        System.out.println("  # Predict from local file");
        System.out.println("  .\\run.ps1 -Command predict -ImagePath \"Data/dogs-vs-cats/train/cat.0.jpg\"");
        System.out.println();
        System.out.println("  # Predict from URL");
        System.out.println("  .\\run.ps1 -Command predict -ImagePath \"https://example.com/dog.jpg\"");
        System.out.println();
        System.out.println("NOTES:");
        System.out.println("  • Before training, ensure the dataset is set up (see DATASET.md)");
        System.out.println("  • Models are saved in the 'models/' directory with metadata JSON files");
        System.out.println("  • Prediction automatically detects the model architecture from metadata");
        System.out.println("  • GPU is used automatically if available, otherwise falls back to CPU");
        System.out.println();
        System.out.println("═══════════════════════════════════════════════════════════════════════");
    }

    /**
     * Trains the Dogs vs Cats classification model.
     */
    private static void trainModel() {
        logger.info("Starting model training...");

        try {
            DogsCatsDataset trainDataSet = DogsCatsDataset.builder()
                    .setDataPath("Data/dogs-vs-cats")
                    .setImageSize(64, 64) // Resize all images to 64x64
                    .setNormalizePixels(true) // Normalize to [0, 1]
                    .setTrainTestSplit(0.8f) // 80% train, 20% validation
                    .optUsage(true) // Training set
                    .setSampling(32, true) // Batch size 32, shuffle
                    .build();

            logger.info("Training dataset loaded successfully!");
            logger.info("  - Total training samples: {}", trainDataSet.size());
            logger.info("  - Number of classes: {}", trainDataSet.getNumClasses());
            logger.info("  - Image size: {}x{} RGB", 64, 64);

            DogsCatsDataset validationDataSet = DogsCatsDataset.builder()
                    .setDataPath("Data/dogs-vs-cats")
                    .setImageSize(64, 64)
                    .setNormalizePixels(true)
                    .setTrainTestSplit(0.8f)
                    .optUsage(false) // Validation set
                    .setSampling(32, false) // Batch size 32, no shuffle
                    .build();

            logger.info("Validation dataset loaded successfully!");
            logger.info("  - Total validation samples: {}", validationDataSet.size());

            // 1. Build CNN architecture
            Model model = ImageClassification.buildCNN(3, trainDataSet.getNumClasses());
            logger.info("Model architecture built successfully!");

            // 2. Create training configuration
            TrainingConfig config = ImageClassification.createTrainingConfig();

            // 3. Train the model
            logger.info("\n🎯 Starting training...");
            int numEpochs = 20;
            Shape inputShape = new Shape(32, 3, 64, 64); // batch_size, channels, height, width

            try (Trainer trainer = model.newTrainer(config)) {
                // Initialize model INSIDE the trainer context
                trainer.initialize(inputShape);
                logger.info("Model initialized successfully!");

                // Use EasyTrain.fit() which automatically handles metrics
                EasyTrain.fit(trainer, numEpochs, trainDataSet, validationDataSet);

                logger.info("\n📊 Final Training Results:");
                logger.info("  {}", trainer.getTrainingResult());

                logger.info("\n✅ Training completed successfully!");

                // Save the trained model
                Path modelsPath = java.nio.file.Paths.get("models");
                String modelName = "dogs-vs-cats-cnn";
                model.save(modelsPath, modelName);
                logger.info("Model saved to: models/{}", modelName);

                // Save model metadata
                saveModelMetadata(
                        modelsPath,
                        modelName,
                        trainDataSet.size(),
                        trainDataSet.getNumClasses(),
                        64,
                        model,
                        trainer);
            }

            model.close();

        } catch (Exception e) {
            logger.error("Error during model training", e);
        }
    }

    /**
     * Trains the Dogs vs Cats classification model with dynamic CNN architecture.
     * The CNN automatically adapts to the specified image size.
     * 
     * @param imageSize Size to resize images to (must be between 32-512)
     */
    private static void trainDynamicModel(int imageSize) {
        logger.info("Starting dynamic model training for {}×{} images...", imageSize, imageSize);
        System.out.println("\n🚀 Dynamic CNN Training Mode");
        System.out.println("   Image Size: " + imageSize + "×" + imageSize);

        try {
            // Validate image size
            if (imageSize < 32 || imageSize > 512) {
                System.err.println("❌ Error: Image size must be between 32 and 512");
                logger.error("Invalid image size: {}. Must be between 32-512", imageSize);
                return;
            }

            // Build datasets with specified image size
            DogsCatsDataset trainDataSet = DogsCatsDataset.builder()
                    .setDataPath("Data/dogs-vs-cats")
                    .setImageSize(imageSize, imageSize)
                    .setNormalizePixels(true)
                    .setTrainTestSplit(0.8f)
                    .optUsage(true)
                    .setSampling(32, true)
                    .build();

            logger.info("Training dataset loaded successfully!");
            logger.info("  - Total training samples: {}", trainDataSet.size());
            logger.info("  - Number of classes: {}", trainDataSet.getNumClasses());
            logger.info("  - Image size: {}×{} RGB", imageSize, imageSize);

            DogsCatsDataset validationDataSet = DogsCatsDataset.builder()
                    .setDataPath("Data/dogs-vs-cats")
                    .setImageSize(imageSize, imageSize)
                    .setNormalizePixels(true)
                    .setTrainTestSplit(0.8f)
                    .optUsage(false)
                    .setSampling(32, false)
                    .build();

            logger.info("Validation dataset loaded successfully!");
            logger.info("  - Total validation samples: {}", validationDataSet.size());

            // Build dynamic CNN architecture
            Model model = ImageClassification.buildDynamicCNN(
                    imageSize,
                    3,
                    trainDataSet.getNumClasses());
            logger.info("Dynamic CNN architecture built successfully!");

            // Create training configuration
            TrainingConfig config = ImageClassification.createTrainingConfig();

            // Train the model
            logger.info("\n🎯 Starting training...");
            int numEpochs = 20;
            Shape inputShape = new Shape(32, 3, imageSize, imageSize);

            try (Trainer trainer = model.newTrainer(config)) {
                trainer.initialize(inputShape);
                logger.info("Model initialized successfully!");

                // Use EasyTrain.fit() which automatically handles metrics
                EasyTrain.fit(trainer, numEpochs, trainDataSet, validationDataSet);

                logger.info("\n📊 Final Training Results:");
                logger.info("  {}", trainer.getTrainingResult());

                logger.info("\n✅ Training completed successfully!");

                // Save the trained model with size-specific name
                Path modelsPath = Paths.get("models");
                String modelName = String.format("dogs-vs-cats-cnn-%dx%d", imageSize, imageSize);
                model.save(modelsPath, modelName);
                logger.info("Model saved to: models/{}", modelName);
                System.out.println("💾 Model saved to: models/" + modelName);

                // Save enhanced metadata
                saveDynamicModelMetadata(
                        modelsPath,
                        modelName,
                        trainDataSet.size(),
                        trainDataSet.getNumClasses(),
                        imageSize,
                        model,
                        trainer);
            }

            model.close();

        } catch (Exception e) {
            logger.error("Error during dynamic model training", e);
            System.err.println("❌ Training failed: " + e.getMessage());
            e.printStackTrace();
        }
    }

    /**
     * Predicts whether an image contains a cat or dog.
     * Supports both local file paths and HTTP/HTTPS URLs.
     * 
     * @param imagePath Path to the image file or URL
     */
    private static void predictImage(String imagePath) {
        logger.info("Starting prediction for image: {}", imagePath);
        System.out.println("\n🔍 Analyzing image: " + imagePath);

        // Check if it's a URL or local path
        boolean isUrl = imagePath.toLowerCase().startsWith("http://") ||
                imagePath.toLowerCase().startsWith("https://");

        // Validate local file exists (skip for URLs)
        if (!isUrl) {
            Path imageFile = Paths.get(imagePath);
            if (!Files.exists(imageFile)) {
                System.err.println("❌ Error: Image file not found: " + imagePath);
                logger.error("Image file not found: {}", imagePath);
                return;
            }
        }

        try {
            // 1. Find the most recent model in the models directory
            Path modelDir = Paths.get("models");

            if (!Files.exists(modelDir) || !Files.isDirectory(modelDir)) {
                System.err.println("❌ Error: Models directory not found");
                System.err.println("   Please run 'train' command first to train the model.");
                logger.error("Models directory not found: {}", modelDir);
                return;
            }

            // Find the most recent model by checking for .params files
            String modelName = findLatestModel(modelDir);

            if (modelName == null) {
                System.err.println("❌ Error: No trained model found in 'models/' directory");
                System.err.println("   Please run 'train' command first to train the model.");
                logger.error("No model files found in: {}", modelDir);
                return;
            }

            logger.info("Loading model: {}", modelName);
            System.out.println("📦 Loading model: " + modelName);

            // Try to load metadata to determine image size and model type
            Path metadataFile = modelDir.resolve(modelName + "-metadata.json");
            int modelImageSize = 64; // Default
            boolean isDynamicModel = false;

            if (Files.exists(metadataFile)) {
                try {
                    String jsonContent = Files.readString(metadataFile, StandardCharsets.UTF_8);
                    Gson gson = new Gson();
                    @SuppressWarnings("unchecked")
                    Map<String, Object> metadata = gson.fromJson(jsonContent, Map.class);

                    // Extract image size from metadata
                    @SuppressWarnings("unchecked")
                    Map<String, Object> datasetInfo = (Map<String, Object>) metadata.get("dataset");
                    if (datasetInfo != null && datasetInfo.containsKey("imageSize")) {
                        String sizeStr = (String) datasetInfo.get("imageSize");
                        modelImageSize = Integer.parseInt(sizeStr.split("x")[0]);
                        logger.info("Detected model image size from metadata: {}×{}", modelImageSize, modelImageSize);
                    }

                    // Check if it's a dynamic model
                    if (metadata.containsKey("modelType")) {
                        String modelType = (String) metadata.get("modelType");
                        isDynamicModel = "Dynamic CNN".equals(modelType);
                    }

                    System.out.println("📋 Model Info: " + modelImageSize + "×" + modelImageSize
                            + (isDynamicModel ? " (Dynamic CNN)" : " (Standard CNN)"));
                } catch (Exception e) {
                    logger.warn("Failed to parse metadata, using default image size: {}", e.getMessage());
                }
            } else {
                logger.warn("Metadata file not found, using default image size: 64×64");
            }

            // Build the model architecture based on metadata
            Model model;
            if (isDynamicModel) {
                model = ImageClassification.buildDynamicCNN(modelImageSize, 3, 2);
                logger.info("Built dynamic CNN architecture for {}×{}", modelImageSize, modelImageSize);
            } else {
                model = ImageClassification.buildCNN(3, 2); // Legacy model
                logger.info("Built standard CNN architecture");
            }

            // Load the trained weights
            model.load(modelDir, modelName);
            logger.info("Model loaded successfully from: {}", modelDir);

            // 2. Load and preprocess the image with correct size
            NDManager manager = NDManager.newBaseManager();
            NDArray imageArray = isUrl
                    ? loadAndPreprocessImageFromUrl(manager, imagePath, modelImageSize, modelImageSize)
                    : loadAndPreprocessImage(manager, Paths.get(imagePath), modelImageSize, modelImageSize);

            // 3. Run inference
            try (Predictor<NDList, NDList> predictor = model.newPredictor(new NoopTranslator())) {
                NDList input = new NDList(imageArray);
                NDList output = predictor.predict(input);
                NDArray logits = output.singletonOrThrow();

                // Debug: Print logits shape and values
                logger.info("Logits shape: {}", logits.getShape());
                logger.info("Logits values: {}", logits);

                // 4. Apply softmax to get probabilities (dimension 1 for class predictions)
                NDArray probabilities = logits.softmax(1);
                float[] probs = probabilities.toFloatArray();

                logger.info("Probabilities: Cat={}, Dog={}", probs[0], probs[1]);

                // 5. Get prediction results
                float catProbability = probs[0] * 100;
                float dogProbability = probs[1] * 100;

                String prediction = catProbability > dogProbability ? "Cat" : "Dog";
                float confidence = Math.max(catProbability, dogProbability);

                // 6. Display results
                System.out.println("\n📊 Prediction Results:");
                System.out.printf("   🐱 Cat:  %.2f%%%n", catProbability);
                System.out.printf("   🐶 Dog:  %.2f%%%n", dogProbability);
                System.out.println();
                System.out.printf("✅ Prediction: %s %s (%.2f%% confidence)%n",
                        prediction.equals("Cat") ? "🐱" : "🐶",
                        prediction,
                        confidence);

                logger.info("Prediction: {} with {}% confidence", prediction, String.format("%.2f", confidence));
            }

            manager.close();
            model.close();

        } catch (ModelException | TranslateException e) {
            System.err.println("❌ Error during prediction: " + e.getMessage());
            logger.error("Error during prediction", e);
        } catch (IOException e) {
            System.err.println("❌ Error loading image or model: " + e.getMessage());
            logger.error("Error loading image or model", e);
        }
    }

    /**
     * Loads an image from file and preprocesses it for the model.
     * 
     * @param manager   NDManager for array creation
     * @param imagePath Path to the image file
     * @param width     Target width for resizing
     * @param height    Target height for resizing
     * @return NDArray representation of the image with shape (1, 3, height, width)
     */
    private static NDArray loadAndPreprocessImage(NDManager manager, Path imagePath, int width, int height)
            throws IOException {
        // Read the image
        BufferedImage img = ImageIO.read(imagePath.toFile());

        if (img == null) {
            throw new IOException("Failed to load image: " + imagePath);
        }

        // Resize image
        if (img.getWidth() != width || img.getHeight() != height) {
            BufferedImage resized = new BufferedImage(width, height, BufferedImage.TYPE_INT_RGB);
            resized.getGraphics().drawImage(img, 0, 0, width, height, null);
            img = resized;
        }

        // Convert to float array (channels * height * width)
        float[] imageArray = new float[3 * height * width];
        int idx = 0;

        // Red channel
        for (int h = 0; h < height; h++) {
            for (int w = 0; w < width; w++) {
                int rgb = img.getRGB(w, h);
                int red = (rgb >> 16) & 0xFF;
                imageArray[idx++] = red / 255.0f; // Normalize to [0, 1]
            }
        }

        // Green channel
        for (int h = 0; h < height; h++) {
            for (int w = 0; w < width; w++) {
                int rgb = img.getRGB(w, h);
                int green = (rgb >> 8) & 0xFF;
                imageArray[idx++] = green / 255.0f;
            }
        }

        // Blue channel
        for (int h = 0; h < height; h++) {
            for (int w = 0; w < width; w++) {
                int rgb = img.getRGB(w, h);
                int blue = rgb & 0xFF;
                imageArray[idx++] = blue / 255.0f;
            }
        }

        // Create NDArray with shape (1, 3, height, width) - batch size of 1
        return manager.create(imageArray).reshape(1, 3, height, width);
    }

    /**
     * Loads an image from URL and preprocesses it for the model.
     * 
     * @param manager  NDManager for array creation
     * @param imageUrl URL of the image
     * @param width    Target width for resizing
     * @param height   Target height for resizing
     * @return NDArray representation of the image with shape (1, 3, height, width)
     */
    private static NDArray loadAndPreprocessImageFromUrl(NDManager manager, String imageUrl, int width, int height)
            throws IOException {
        logger.info("Downloading image from URL: {}", imageUrl);
        System.out.println("⬇️  Downloading image from URL...");

        // Download image from URL using modern URI approach
        URI uri = URI.create(imageUrl);
        BufferedImage img = ImageIO.read(uri.toURL());
        if (img == null) {
            throw new IOException("Failed to load image from URL: " + imageUrl);
        }

        logger.info("Image downloaded successfully. Original size: {}x{}", img.getWidth(), img.getHeight());

        // Resize image
        if (img.getWidth() != width || img.getHeight() != height) {
            BufferedImage resized = new BufferedImage(width, height, BufferedImage.TYPE_INT_RGB);
            resized.getGraphics().drawImage(img, 0, 0, width, height, null);
            img = resized;
        }

        // Convert to float array (channels * height * width)
        float[] imageArray = new float[3 * height * width];
        int idx = 0;

        // Red channel
        for (int h = 0; h < height; h++) {
            for (int w = 0; w < width; w++) {
                int rgb = img.getRGB(w, h);
                int red = (rgb >> 16) & 0xFF;
                imageArray[idx++] = red / 255.0f; // Normalize to [0, 1]
            }
        }

        // Green channel
        for (int h = 0; h < height; h++) {
            for (int w = 0; w < width; w++) {
                int rgb = img.getRGB(w, h);
                int green = (rgb >> 8) & 0xFF;
                imageArray[idx++] = green / 255.0f;
            }
        }

        // Blue channel
        for (int h = 0; h < height; h++) {
            for (int w = 0; w < width; w++) {
                int rgb = img.getRGB(w, h);
                int blue = rgb & 0xFF;
                imageArray[idx++] = blue / 255.0f;
            }
        }

        // Create NDArray with shape (1, 3, height, width) - batch size of 1
        return manager.create(imageArray).reshape(1, 3, height, width);
    }

    /**
     * Finds the most recently modified model in the models directory.
     * 
     * @param modelDir Path to the models directory
     * @return Model name (without extension) or null if no model found
     */
    private static String findLatestModel(Path modelDir) {
        try {
            // Find all .params files in the directory
            return Files.list(modelDir)
                    .filter(path -> path.toString().endsWith("-0000.params"))
                    .max((p1, p2) -> {
                        try {
                            return Files.getLastModifiedTime(p1).compareTo(Files.getLastModifiedTime(p2));
                        } catch (IOException e) {
                            return 0;
                        }
                    })
                    .map(path -> {
                        String fileName = path.getFileName().toString();
                        // Remove the "-0000.params" suffix
                        return fileName.substring(0, fileName.length() - "-0000.params".length());
                    })
                    .orElse(null);
        } catch (IOException e) {
            logger.error("Error searching for model files", e);
            return null;
        }
    }

    /**
     * Saves model metadata to a JSON file alongside the trained model.
     * 
     * @param modelDir        Directory where the model is saved
     * @param modelName       Name of the model (without extension)
     * @param trainingSamples Number of training samples
     * @param numClasses      Number of output classes
     * @param imageSize       Size of input images (width/height)
     * @param model           The trained model
     * @param trainer         The trainer with training results
     */
    private static void saveModelMetadata(
            Path modelDir,
            String modelName,
            long trainingSamples,
            int numClasses,
            int imageSize,
            Model model,
            Trainer trainer) {
        try {
            Map<String, Object> metadata = new LinkedHashMap<>();

            // Basic model information
            metadata.put("modelName", modelName);
            metadata.put("trainingDate", LocalDateTime.now().format(DateTimeFormatter.ISO_LOCAL_DATE_TIME));
            metadata.put("djlVersion", "0.28.0");
            metadata.put("pytorchVersion", "2.0.1");

            // Dataset information
            Map<String, Object> datasetInfo = new LinkedHashMap<>();
            datasetInfo.put("totalTrainingSamples", trainingSamples);
            datasetInfo.put("numberOfClasses", numClasses);
            datasetInfo.put("imageSize", imageSize + "x" + imageSize);
            datasetInfo.put("imageChannels", 3);
            datasetInfo.put("inputShape", "[batch_size, 3, " + imageSize + ", " + imageSize + "]");
            datasetInfo.put("classes", new String[] { "cat", "dog" });
            metadata.put("dataset", datasetInfo);

            // Model architecture information
            Map<String, Object> architectureInfo = new LinkedHashMap<>();
            architectureInfo.put("type", "CNN");
            architectureInfo.put("description", "Modern CNN with Dropout regularization");
            architectureInfo.put("parameterCount", model.getBlock().getParameters().size());
            architectureInfo.put("architecture", new String[] {
                    "Block 1: 2x Conv2d(32 filters, 3x3) -> ReLU -> MaxPool -> Dropout(0.25)",
                    "Block 2: 2x Conv2d(64 filters, 3x3) -> ReLU -> MaxPool -> Dropout(0.25)",
                    "Block 3: Conv2d(128 filters, 3x3) -> ReLU -> MaxPool",
                    "Flatten -> FC(512) -> Dropout(0.5) -> FC(256) -> Dropout(0.5) -> FC(2)"
            });
            metadata.put("architecture", architectureInfo);

            // Training configuration
            Map<String, Object> trainingInfo = new LinkedHashMap<>();
            trainingInfo.put("epochs", trainer.getTrainingResult().getEpoch());
            trainingInfo.put("batchSize", 32);
            trainingInfo.put("optimizer", "Adam");
            trainingInfo.put("learningRate", 0.001);
            trainingInfo.put("lossFunction", "Softmax Cross Entropy");
            trainingInfo.put("trainTestSplit", "80/20");
            metadata.put("training", trainingInfo);

            // Training results
            Map<String, Object> resultsInfo = new LinkedHashMap<>();

            // Get metrics from training result
            ai.djl.training.TrainingResult result = trainer.getTrainingResult();

            // Training metrics
            float trainAccuracy = result.getTrainEvaluation("Accuracy");
            float trainLoss = result.getTrainLoss();

            // Validation metrics
            float validationAccuracy = result.getValidateEvaluation("Accuracy");
            float validationLoss = result.getValidateLoss();

            resultsInfo.put("finalTrainAccuracy", String.format("%.2f%%", trainAccuracy * 100));
            resultsInfo.put("finalTrainLoss", String.format("%.4f", trainLoss));
            resultsInfo.put("finalValidationAccuracy", String.format("%.2f%%", validationAccuracy * 100));
            resultsInfo.put("finalValidationLoss", String.format("%.4f", validationLoss));
            metadata.put("results", resultsInfo);

            // Device information
            metadata.put("device", trainer.getDevices()[0].toString());

            // Convert to JSON and save
            Gson gson = new GsonBuilder().setPrettyPrinting().create();
            String json = gson.toJson(metadata);

            // Save to file with same name as model but .json extension
            Path metadataFile = modelDir.resolve(modelName + "-metadata.json");
            Files.writeString(metadataFile, json, StandardCharsets.UTF_8);

            logger.info("Model metadata saved to: {}", metadataFile);
            System.out.println("📄 Model metadata saved to: " + metadataFile.getFileName());

        } catch (Exception e) {
            logger.error("Error saving model metadata", e);
            System.err.println("⚠️  Warning: Failed to save model metadata: " + e.getMessage());
        }
    }

    /**
     * Saves enhanced model metadata for dynamic CNN models.
     * Includes detailed architecture information with layer-by-layer breakdown.
     * 
     * @param modelDir        Directory where the model is saved
     * @param modelName       Name of the model (without extension)
     * @param trainingSamples Number of training samples
     * @param numClasses      Number of output classes
     * @param imageSize       Size of input images (width/height)
     * @param model           The trained model
     * @param trainer         The trainer with training results
     */
    private static void saveDynamicModelMetadata(
            Path modelDir,
            String modelName,
            long trainingSamples,
            int numClasses,
            int imageSize,
            Model model,
            Trainer trainer) {
        try {
            Map<String, Object> metadata = new LinkedHashMap<>();

            // Basic model information
            metadata.put("modelName", modelName);
            metadata.put("modelType", "Dynamic CNN");
            metadata.put("trainingDate", LocalDateTime.now().format(DateTimeFormatter.ISO_LOCAL_DATE_TIME));
            metadata.put("djlVersion", "0.28.0");
            metadata.put("pytorchVersion", "2.0.1");

            // Dataset information
            Map<String, Object> datasetInfo = new LinkedHashMap<>();
            datasetInfo.put("totalTrainingSamples", trainingSamples);
            datasetInfo.put("numberOfClasses", numClasses);
            datasetInfo.put("imageSize", imageSize + "x" + imageSize);
            datasetInfo.put("imageChannels", 3);
            datasetInfo.put("inputShape", "[batch_size, 3, " + imageSize + ", " + imageSize + "]");
            datasetInfo.put("classes", new String[] { "cat", "dog" });
            metadata.put("dataset", datasetInfo);

            // Calculate architecture details
            int numBlocks = (int) (Math.log(imageSize) / Math.log(2)) - 3;
            numBlocks = Math.max(2, Math.min(numBlocks, 6));

            int[] filters = new int[numBlocks];
            for (int i = 0; i < numBlocks; i++) {
                filters[i] = Math.min(32 * (int) Math.pow(2, i), 512);
            }

            // Model architecture information
            Map<String, Object> architectureInfo = new LinkedHashMap<>();
            architectureInfo.put("type", "Dynamic CNN with Global Average Pooling");
            architectureInfo.put("description",
                    "Automatically scaled CNN architecture based on input image size");
            architectureInfo.put("imageSize", imageSize);
            architectureInfo.put("numConvBlocks", numBlocks);
            architectureInfo.put("filters", filters);
            architectureInfo.put("poolingStrategy", "Global Average Pooling");
            architectureInfo.put("totalParameters", model.getBlock().getParameters().size());
            architectureInfo.put("convLayers", numBlocks * 2);
            architectureInfo.put("fcLayers", 1);

            // Build architecture description
            java.util.List<String> archDescription = new java.util.ArrayList<>();
            int currentSize = imageSize;
            for (int i = 0; i < numBlocks; i++) {
                archDescription.add(String.format(
                        "Block %d: 2×Conv2d(%d filters, 3×3) → ReLU → MaxPool(2×2)%s → %d×%d",
                        i + 1,
                        filters[i],
                        (i < numBlocks - 1 ? " → Dropout(0.25)" : ""),
                        currentSize / 2,
                        currentSize / 2));
                currentSize = currentSize / 2;
            }
            archDescription.add("Global Average Pooling → " + filters[numBlocks - 1]);
            archDescription.add("Flatten → FC(" + numClasses + ")");
            architectureInfo.put("layerByLayer", archDescription);

            metadata.put("architecture", architectureInfo);

            // Training configuration
            Map<String, Object> trainingInfo = new LinkedHashMap<>();
            trainingInfo.put("epochs", trainer.getTrainingResult().getEpoch());
            trainingInfo.put("batchSize", 32);
            trainingInfo.put("optimizer", "Adam");
            trainingInfo.put("learningRate", 0.001);
            trainingInfo.put("lossFunction", "Softmax Cross Entropy");
            trainingInfo.put("trainTestSplit", "80/20");
            metadata.put("training", trainingInfo);

            // Training results
            Map<String, Object> resultsInfo = new LinkedHashMap<>();
            ai.djl.training.TrainingResult result = trainer.getTrainingResult();

            float trainAccuracy = result.getTrainEvaluation("Accuracy");
            float trainLoss = result.getTrainLoss();
            float validationAccuracy = result.getValidateEvaluation("Accuracy");
            float validationLoss = result.getValidateLoss();

            resultsInfo.put("finalTrainAccuracy", String.format("%.2f%%", trainAccuracy * 100));
            resultsInfo.put("finalTrainLoss", String.format("%.4f", trainLoss));
            resultsInfo.put("finalValidationAccuracy", String.format("%.2f%%", validationAccuracy * 100));
            resultsInfo.put("finalValidationLoss", String.format("%.4f", validationLoss));
            metadata.put("results", resultsInfo);

            // Device information
            metadata.put("device", trainer.getDevices()[0].toString());

            // Convert to JSON and save
            Gson gson = new GsonBuilder().setPrettyPrinting().create();
            String json = gson.toJson(metadata);

            Path metadataFile = modelDir.resolve(modelName + "-metadata.json");
            Files.writeString(metadataFile, json, StandardCharsets.UTF_8);

            logger.info("Model metadata saved to: {}", metadataFile);
            System.out.println("📄 Model metadata saved to: " + metadataFile.getFileName());

        } catch (Exception e) {
            logger.error("Error saving dynamic model metadata", e);
            System.err.println("⚠️  Warning: Failed to save model metadata: " + e.getMessage());
        }
    }

}