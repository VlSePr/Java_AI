package com.javaai;

import ai.djl.Application;
import ai.djl.MalformedModelException;
import ai.djl.inference.Predictor;
import ai.djl.modality.Classifications;
import ai.djl.modality.cv.Image;
import ai.djl.modality.cv.ImageFactory;
import ai.djl.repository.zoo.Criteria;
import ai.djl.repository.zoo.ModelNotFoundException;
import ai.djl.repository.zoo.ZooModel;
import ai.djl.translate.TranslateException;
import ai.djl.training.util.ProgressBar;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.awt.*;
import java.awt.image.BufferedImage;
import java.io.IOException;

/**
 * Advanced DJL examples with pre-trained models
 */
public class MLExamples {
    private static final Logger logger = LoggerFactory.getLogger(MLExamples.class);

    /**
     * Demonstrates image classification using a pre-trained ResNet model
     */
    public static void demonstrateImageClassification() {
        System.out.println("\n🖼️ Image Classification Demo:");

        try {
            // Create criteria for loading a pre-trained ResNet model
            Criteria<Image, Classifications> criteria = Criteria.builder()
                    .optApplication(Application.CV.IMAGE_CLASSIFICATION)
                    .setTypes(Image.class, Classifications.class)
                    .optFilter("dataset", "imagenet")
                    .optFilter("layers", "50")
                    .optFilter("flavor", "v1")
                    .optEngine("PyTorch")
                    .optProgress(new ProgressBar())
                    .build();

            // Load the model
            try (ZooModel<Image, Classifications> model = criteria.loadModel()) {
                logger.info("Model loaded successfully: " + model.getName());

                // Create a simple test image (colored rectangle)
                BufferedImage bufferedImage = new BufferedImage(224, 224, BufferedImage.TYPE_INT_RGB);
                Graphics2D g2d = bufferedImage.createGraphics();
                g2d.setColor(Color.BLUE);
                g2d.fillRect(0, 0, 224, 224);
                g2d.setColor(Color.WHITE);
                g2d.fillOval(50, 50, 124, 124);
                g2d.dispose();

                Image image = ImageFactory.getInstance().fromImage(bufferedImage);

                try (Predictor<Image, Classifications> predictor = model.newPredictor()) {
                    Classifications classifications = predictor.predict(image);

                    System.out.println("🎯 Top 5 predictions for test image:");
                    for (int i = 0; i < Math.min(5, classifications.items().size()); i++) {
                        Classifications.Classification classification = classifications.item(i);
                        System.out.printf("  %d. %s: %.2f%%\n",
                                i + 1,
                                classification.getClassName(),
                                classification.getProbability() * 100);
                    }
                }
            }

        } catch (ModelNotFoundException e) {
            System.out.println("⚠️ Pre-trained model not found. This is normal on first run.");
            System.out.println("   Models will be downloaded automatically when internet is available.");
            logger.warn("Model not found", e);
        } catch (MalformedModelException | IOException | TranslateException e) {
            System.out.println("⚠️ Could not load pre-trained model: " + e.getMessage());
            logger.warn("Model loading issue", e);
        }
    }

    /**
     * Demonstrates text processing capabilities
     */
    public static void demonstrateTextProcessing() {
        System.out.println("\n📝 Text Processing Demo:");

        // This is a placeholder for text processing
        // In a real scenario, you would load models like BERT for NLP tasks
        System.out.println("  📚 Text processing features available in DJL:");
        System.out.println("    • Sentiment Analysis");
        System.out.println("    • Named Entity Recognition");
        System.out.println("    • Question Answering");
        System.out.println("    • Text Classification");
        System.out.println("    • Machine Translation");
        System.out.println("  💡 Use HuggingFace models through DJL for these tasks!");
    }

    /**
     * Demonstrates available model applications
     */
    public static void demonstrateAvailableApplications() {
        System.out.println("\n🧠 Available ML Applications in DJL:");

        System.out.println("  Computer Vision:");
        System.out.println("    • Image Classification");
        System.out.println("    • Object Detection");
        System.out.println("    • Semantic Segmentation");
        System.out.println("    • Face Detection");
        System.out.println("    • Pose Estimation");

        System.out.println("  Natural Language Processing:");
        System.out.println("    • Sentiment Analysis");
        System.out.println("    • Question Answering");
        System.out.println("    • Text Classification");
        System.out.println("    • Named Entity Recognition");

        System.out.println("  Tabular Data:");
        System.out.println("    • Linear Regression");
        System.out.println("    • Logistic Regression");
        System.out.println("    • XGBoost Integration");

        System.out.println("  Audio Processing:");
        System.out.println("    • Speech Recognition");
        System.out.println("    • Audio Classification");
    }
}