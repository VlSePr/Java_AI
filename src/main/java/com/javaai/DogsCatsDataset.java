package com.javaai;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.training.dataset.RandomAccessDataset;
import ai.djl.training.dataset.Record;
import ai.djl.util.Progress;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.stream.Collectors;

/**
 * Dataset loader for Dogs vs Cats image classification.
 * Handles loading images from the train folder where filenames contain labels
 * (e.g., cat.9.jpg, dog.234.jpg).
 */
public class DogsCatsDataset extends RandomAccessDataset {

    private static final Logger logger = LoggerFactory.getLogger(DogsCatsDataset.class);

    private final List<ImageLabel> imagePaths;
    private final int imageWidth;
    private final int imageHeight;
    private final boolean normalizePixels;

    /**
     * Represents an image file and its label.
     */
    private static class ImageLabel {
        Path path;
        int label;

        ImageLabel(Path path, int label) {
            this.path = path;
            this.label = label;
        }
    }

    /**
     * Creates a Dogs vs Cats dataset.
     * 
     * @param builder Builder instance
     */
    private DogsCatsDataset(Builder builder) {
        super(builder);
        this.imagePaths = builder.imagePaths;
        this.imageWidth = builder.imageWidth;
        this.imageHeight = builder.imageHeight;
        this.normalizePixels = builder.normalizePixels;
    }

    /**
     * Loads an image and converts it to NDArray.
     * 
     * @param manager   NDManager for array creation
     * @param imagePath Path to the image file
     * @return NDArray representation of the image (channels, height, width)
     */
    private NDArray loadImage(NDManager manager, Path imagePath) throws IOException {
        BufferedImage img = ImageIO.read(imagePath.toFile());

        if (img == null) {
            throw new IOException("Failed to load image: " + imagePath);
        }

        // Resize image if needed
        if (img.getWidth() != imageWidth || img.getHeight() != imageHeight) {
            BufferedImage resized = new BufferedImage(imageWidth, imageHeight, BufferedImage.TYPE_INT_RGB);
            resized.getGraphics().drawImage(img, 0, 0, imageWidth, imageHeight, null);
            img = resized;
        }

        // Convert to flat float array (channels * height * width)
        float[] imageArray = new float[3 * imageHeight * imageWidth];

        int idx = 0;
        // Red channel
        for (int h = 0; h < imageHeight; h++) {
            for (int w = 0; w < imageWidth; w++) {
                int rgb = img.getRGB(w, h);
                int red = (rgb >> 16) & 0xFF;
                imageArray[idx++] = normalizePixels ? red / 255.0f : red;
            }
        }

        // Green channel
        for (int h = 0; h < imageHeight; h++) {
            for (int w = 0; w < imageWidth; w++) {
                int rgb = img.getRGB(w, h);
                int green = (rgb >> 8) & 0xFF;
                imageArray[idx++] = normalizePixels ? green / 255.0f : green;
            }
        }

        // Blue channel
        for (int h = 0; h < imageHeight; h++) {
            for (int w = 0; w < imageWidth; w++) {
                int rgb = img.getRGB(w, h);
                int blue = rgb & 0xFF;
                imageArray[idx++] = normalizePixels ? blue / 255.0f : blue;
            }
        }

        // Create NDArray with shape (3, height, width)
        return manager.create(imageArray).reshape(3, imageHeight, imageWidth);
    }

    @Override
    public Record get(NDManager manager, long index) throws IOException {
        ImageLabel imageLabel = imagePaths.get((int) index);

        // Load and process image
        NDArray imageArray = loadImage(manager, imageLabel.path);

        // Create label array
        NDArray labelArray = manager.create(imageLabel.label);

        return new Record(new NDList(imageArray), new NDList(labelArray));
    }

    @Override
    protected long availableSize() {
        return imagePaths.size();
    }

    @Override
    public void prepare(Progress progress) {
        // Dataset is already prepared in the builder
    }

    /**
     * Gets the number of classes in the dataset (2 for dogs vs cats).
     */
    public int getNumClasses() {
        return 2;
    }

    /**
     * Gets the image dimensions.
     */
    public int[] getImageSize() {
        return new int[] { 3, imageHeight, imageWidth }; // channels, height, width
    }

    /**
     * Builder for DogsCatsDataset.
     */
    public static final class Builder extends BaseBuilder<Builder> {

        private String dataPath;
        private int imageWidth = 64;
        private int imageHeight = 64;
        private boolean normalizePixels = true;
        private float trainTestSplit = 0.8f;
        private boolean isTraining = true;
        private List<ImageLabel> imagePaths;

        /**
         * Sets the path to the dataset directory (parent of train folder).
         * 
         * @param path Path to dataset directory
         * @return this builder
         */
        public Builder setDataPath(String path) {
            this.dataPath = path;
            return this;
        }

        /**
         * Sets the image dimensions to resize all images to.
         * 
         * @param width  Target width
         * @param height Target height
         * @return this builder
         */
        public Builder setImageSize(int width, int height) {
            this.imageWidth = width;
            this.imageHeight = height;
            return this;
        }

        /**
         * Sets whether to normalize pixel values to [0, 1].
         * 
         * @param normalize true to normalize, false to keep [0, 255]
         * @return this builder
         */
        public Builder setNormalizePixels(boolean normalize) {
            this.normalizePixels = normalize;
            return this;
        }

        /**
         * Sets the train/validation split ratio.
         * 
         * @param ratio Fraction of data to use for training (e.g., 0.8 for 80%)
         * @return this builder
         */
        public Builder setTrainTestSplit(float ratio) {
            this.trainTestSplit = ratio;
            return this;
        }

        /**
         * Sets whether this is a training or validation dataset.
         * 
         * @param training true for training set, false for validation set
         * @return this builder
         */
        public Builder optUsage(boolean training) {
            this.isTraining = training;
            return this;
        }

        /**
         * Loads the dataset from disk.
         */
        private void loadDataset() throws IOException {
            if (dataPath == null) {
                throw new IllegalStateException("Data path must be set");
            }

            Path trainPath = Paths.get(dataPath, "train");

            if (!Files.exists(trainPath)) {
                throw new IOException("Train directory not found: " + trainPath);
            }

            logger.info("Loading Dogs vs Cats dataset from: {}", trainPath);

            // Load all image paths and extract labels
            List<ImageLabel> allImages = new ArrayList<>();

            try (var stream = Files.list(trainPath)) {
                List<Path> imageFiles = stream
                        .filter(p -> {
                            String name = p.getFileName().toString().toLowerCase();
                            return name.endsWith(".jpg") || name.endsWith(".jpeg") || name.endsWith(".png");
                        })
                        .collect(Collectors.toList());

                logger.info("Found {} images", imageFiles.size());

                for (Path imagePath : imageFiles) {
                    String filename = imagePath.getFileName().toString();
                    int label = extractLabel(filename);

                    if (label != -1) {
                        allImages.add(new ImageLabel(imagePath, label));
                    } else {
                        logger.warn("Could not extract label from filename: {}", filename);
                    }
                }
            }

            if (allImages.isEmpty()) {
                throw new IOException("No valid images found in: " + trainPath);
            }

            // Shuffle for random split
            Collections.shuffle(allImages);

            // Split into train and validation
            int trainSize = (int) (allImages.size() * trainTestSplit);

            if (isTraining) {
                imagePaths = allImages.subList(0, trainSize);
                logger.info("Training set size: {}", imagePaths.size());
            } else {
                imagePaths = allImages.subList(trainSize, allImages.size());
                logger.info("Validation set size: {}", imagePaths.size());
            }

            // Count labels
            long catCount = imagePaths.stream().filter(il -> il.label == 0).count();
            long dogCount = imagePaths.stream().filter(il -> il.label == 1).count();
            logger.info("Cats: {}, Dogs: {}", catCount, dogCount);
        }

        /**
         * Extracts label from filename.
         * Returns 0 for cat, 1 for dog, -1 if unable to determine.
         */
        private int extractLabel(String filename) {
            String lower = filename.toLowerCase();

            if (lower.startsWith("cat.")) {
                return 0; // Cat
            } else if (lower.startsWith("dog.")) {
                return 1; // Dog
            }

            return -1; // Unknown
        }

        @Override
        protected Builder self() {
            return this;
        }

        /**
         * Builds the dataset.
         * 
         * @return DogsCatsDataset instance
         */
        public DogsCatsDataset build() throws IOException {
            loadDataset();
            return new DogsCatsDataset(this);
        }
    }

    /**
     * Creates a new builder.
     * 
     * @return Builder instance
     */
    public static Builder builder() {
        return new Builder();
    }
}
