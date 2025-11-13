package com.javaai;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.DisplayName;
import static org.junit.jupiter.api.Assertions.*;

/**
 * Test class for JavaAIApplication and DJL functionality
 */
class JavaAIApplicationTest {

    @Test
    @DisplayName("Test main method execution")
    void testMainMethod() {
        // This test verifies that the main method can be called without exceptions
        assertDoesNotThrow(() -> {
            JavaAIApplication.main(new String[] {});
        });
    }

    @Test
    @DisplayName("Test DJL NDArray basic operations")
    void testDJLBasicOperations() {
        try (NDManager manager = NDManager.newBaseManager()) {
            // Test basic tensor creation
            NDArray array1 = manager.create(new float[] { 1, 2, 3, 4, 5 });
            NDArray array2 = manager.create(new float[] { 2, 4, 6, 8, 10 });

            // Test array properties
            assertEquals(5, array1.size());
            assertEquals(5, array2.size());

            // Test arithmetic operations
            NDArray sum = array1.add(array2);
            NDArray expectedSum = manager.create(new float[] { 3, 6, 9, 12, 15 });

            // Compare arrays element by element
            for (int i = 0; i < 5; i++) {
                assertEquals(expectedSum.getFloat(i), sum.getFloat(i), 0.001f);
            }

            // Test reduction operations
            float mean = array1.mean().getFloat();
            assertEquals(3.0f, mean, 0.001f);

            float max = array1.max().getFloat();
            assertEquals(5.0f, max, 0.001f);

            float min = array1.min().getFloat();
            assertEquals(1.0f, min, 0.001f);
        }
    }

    @Test
    @DisplayName("Test DJL matrix operations")
    void testDJLMatrixOperations() {
        try (NDManager manager = NDManager.newBaseManager()) {
            // Create matrices
            NDArray matrix1 = manager.create(new float[][] { { 1, 2 }, { 3, 4 } });
            NDArray matrix2 = manager.create(new float[][] { { 5, 6 }, { 7, 8 } });

            // Test matrix multiplication
            NDArray product = matrix1.dot(matrix2);

            // Expected result: [[19, 22], [43, 50]]
            assertEquals(19.0f, product.getFloat(0L, 0L), 0.001f);
            assertEquals(22.0f, product.getFloat(0L, 1L), 0.001f);
            assertEquals(43.0f, product.getFloat(1L, 0L), 0.001f);
            assertEquals(50.0f, product.getFloat(1L, 1L), 0.001f);

            // Test matrix transpose
            NDArray transposed = matrix1.transpose();
            assertEquals(1.0f, transposed.getFloat(0L, 0L), 0.001f);
            assertEquals(3.0f, transposed.getFloat(0L, 1L), 0.001f);
            assertEquals(2.0f, transposed.getFloat(1L, 0L), 0.001f);
            assertEquals(4.0f, transposed.getFloat(1L, 1L), 0.001f);
        }
    }

    @Test
    @DisplayName("Test DJL Verification functionality")
    void testDJLVerification() {
        // This test verifies that the DJL verification methods can be called without
        // exceptions
        assertDoesNotThrow(() -> {
            DJLVerification.runAllTests();
        });
    }

    @Test
    @DisplayName("Test engine availability")
    void testEngineAvailability() {
        try (NDManager manager = NDManager.newBaseManager()) {
            assertNotNull(manager.getEngine());
            assertEquals("PyTorch", manager.getEngine().getEngineName());
            System.out.println("Engine: " + manager.getEngine().getEngineName() +
                    " Version: " + manager.getEngine().getVersion());
        }
    }
}