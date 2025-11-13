package com.javaai;

import ai.djl.Model;
import ai.djl.ndarray.types.Shape;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.IOException;

/**
 * Example demonstrating how to use the DogsCatsDataset for training.
 * This class shows the complete workflow from loading data to training a CNN.
 */
public class DogsCatsTrainingExample {

    private static final Logger logger = LoggerFactory.getLogger(DogsCatsTrainingExample.class);

    /**
     * Demonstrates loading and preparing the Dogs vs Cats dataset.
     */
    public static void demonstrateDatasetLoading() {
        logger.info("=== Dogs vs Cats Dataset Loading Example ===\n");

        try {
            // Build training dataset
            logger.info("Loading training dataset...");
            DogsCatsDataset trainDataset = DogsCatsDataset.builder()
                    .setDataPath("Data/dogs-vs-cats")
                    .setImageSize(64, 64) // Resize all images to 64x64
                    .setNormalizePixels(true) // Normalize to [0, 1]
                    .setTrainTestSplit(0.8f) // 80% train, 20% validation
                    .optUsage(true) // Training set
                    .setSampling(32, true) // Batch size 32, shuffle
                    .build();

            logger.info("Training dataset loaded successfully!");
            logger.info("  - Total training samples: {}", trainDataset.size());
            logger.info("  - Number of classes: {}", trainDataset.getNumClasses());
            logger.info("  - Image size: {}x{} RGB", 64, 64);

            // Build validation dataset
            logger.info("\nLoading validation dataset...");
            DogsCatsDataset validationDataset = DogsCatsDataset.builder()
                    .setDataPath("Data/dogs-vs-cats")
                    .setImageSize(64, 64)
                    .setNormalizePixels(true)
                    .setTrainTestSplit(0.8f)
                    .optUsage(false) // Validation set
                    .setSampling(32, false) // Batch size 32, no shuffle
                    .build();

            logger.info("Validation dataset loaded successfully!");
            logger.info("  - Total validation samples: {}", validationDataset.size());

            logger.info("\n=== Dataset loading completed! ===");

        } catch (IOException e) {
            logger.error("Error loading dataset", e);
            logger.error("Make sure the Data/dogs-vs-cats/train directory exists with images");
        }
    }

    /**
     * Demonstrates the complete training workflow (skeleton).
     * This shows how to integrate the dataset with the CNN model.
     */
    public static void demonstrateTrainingWorkflow() {
        logger.info("\n=== Training Workflow Example ===\n");

        try {
            // 1. Load datasets
            logger.info("Step 1: Loading datasets...");
            DogsCatsDataset trainDataset = DogsCatsDataset.builder()
                    .setDataPath("Data/dogs-vs-cats")
                    .setImageSize(64, 64)
                    .setNormalizePixels(true)
                    .setTrainTestSplit(0.8f)
                    .optUsage(true)
                    .setSampling(32, true)
                    .build();

            DogsCatsDataset validationDataset = DogsCatsDataset.builder()
                    .setDataPath("Data/dogs-vs-cats")
                    .setImageSize(64, 64)
                    .setNormalizePixels(true)
                    .setTrainTestSplit(0.8f)
                    .optUsage(false)
                    .setSampling(32, false)
                    .build();

            // 2. Build CNN model
            logger.info("Step 2: Building CNN model...");
            Model model = ImageClassification.buildCNN(3, 2); // 3 channels (RGB), 2 classes (dog/cat)

            // 3. Initialize model
            logger.info("Step 3: Initializing model...");
            Shape inputShape = new Shape(32, 3, 64, 64); // batch_size, channels, height, width
            ImageClassification.initializeModel(model, inputShape);

            // 4. Create training configuration
            logger.info("Step 4: Creating training configuration...");
            ImageClassification.createTrainingConfig();

            // 5. Training loop skeleton
            logger.info("Step 5: Training loop (skeleton)...");
            logger.info("\nTo train the model, use code like this:");
            logger.info("```java");
            logger.info("try (Trainer trainer = model.newTrainer(config)) {");
            logger.info("    trainer.initialize(inputShape);");
            logger.info("    ");
            logger.info("    for (int epoch = 0; epoch < numEpochs; epoch++) {");
            logger.info("        for (Batch batch : trainer.iterateDataset(trainDataset)) {");
            logger.info("            EasyTrain.trainBatch(trainer, batch);");
            logger.info("            trainer.step();");
            logger.info("            batch.close();");
            logger.info("        }");
            logger.info("        ");
            logger.info("        // Validation");
            logger.info("        for (Batch batch : trainer.iterateDataset(validationDataset)) {");
            logger.info("            EasyTrain.validateBatch(trainer, batch);");
            logger.info("            batch.close();");
            logger.info("        }");
            logger.info("    }");
            logger.info("}");
            logger.info("```");

            model.close();
            logger.info("\n=== Workflow demonstration completed! ===");

        } catch (IOException e) {
            logger.error("Error in training workflow", e);
        }
    }

    /**
     * Main method to run the examples.
     * Note: This is just for demonstration. The actual entry point is
     * JavaAIApplication.
     */
    public static void runExamples() {
        demonstrateDatasetLoading();
        demonstrateTrainingWorkflow();
    }
}
