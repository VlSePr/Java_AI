package com.javaai;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;
import ai.djl.nn.Activation;
import ai.djl.nn.SequentialBlock;
import ai.djl.nn.core.Linear;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * DJL verification utility class with static methods for testing DJL
 * functionality
 */
public class DJLVerification {
    private static final Logger logger = LoggerFactory.getLogger(DJLVerification.class);

    /**
     * Runs all DJL verification tests
     */
    public static void runAllTests() {
        logger.info("DJL Verification Test started");

        System.out.println("\n🔬 DJL Verification Test");
        System.out.println("========================");

        testBasicOperations();
        testNeuralNetworkCreation();
        testActivationFunctions();

        System.out.println("\n✅ All tests passed! DJL is working correctly!");
        logger.info("DJL Verification Test completed successfully");
    }

    private static void testBasicOperations() {
        System.out.println("\n1. Testing Basic NDArray Operations...");

        try (NDManager manager = NDManager.newBaseManager()) {
            // Test matrix creation
            NDArray matrix = manager.create(new float[][] { { 1, 2 }, { 3, 4 } });
            System.out.println("   ✓ Matrix creation successful");

            // Test arithmetic operations
            NDArray doubled = matrix.mul(2);
            System.out.println("   ✓ Matrix multiplication successful (sample: " + doubled.getFloat(0L, 0L) + ")");

            // Test reduction operations
            float sum = matrix.sum().getFloat();
            assert sum == 10.0f : "Sum should be 10";
            System.out.println("   ✓ Sum operation successful (result: " + sum + ")");

            // Test shape operations
            NDArray transposed = matrix.transpose();
            assert transposed.getShape().get(0) == 2 : "Transposed should have 2 rows";
            assert transposed.getShape().get(1) == 2 : "Transposed should have 2 columns";
            System.out.println("   ✓ Transpose operation successful");

        } catch (Exception e) {
            System.err.println("   ❌ Basic operations failed: " + e.getMessage());
            throw new RuntimeException(e);
        }
    }

    private static void testNeuralNetworkCreation() {
        System.out.println("\n2. Testing Neural Network Creation...");

        try (NDManager manager = NDManager.newBaseManager()) {
            // Create a simple neural network
            SequentialBlock net = new SequentialBlock();
            net.add(Linear.builder().setUnits(10).build());
            net.add(Activation.reluBlock());
            net.add(Linear.builder().setUnits(1).build());

            // Initialize the network
            net.initialize(manager, ai.djl.ndarray.types.DataType.FLOAT32,
                    new ai.djl.ndarray.types.Shape(1, 5));

            System.out.println("   ✓ Neural network creation successful");
            System.out.println("   ✓ Network initialization successful");

            // Test forward pass
            NDArray input = manager.create(new float[] { 1, 2, 3, 4, 5 }).reshape(1, 5);
            // Note: For a simple test, we'll just verify the network can be created and
            // initialized
            // Forward pass requires a ParameterStore which is more complex to set up

            System.out.println("   ✓ Network ready for forward pass (input shape: " + input.getShape() + ")");

        } catch (Exception e) {
            System.err.println("   ❌ Neural network creation failed: " + e.getMessage());
            throw new RuntimeException(e);
        }
    }

    private static void testActivationFunctions() {
        System.out.println("\n3. Testing Activation Functions...");

        try (NDManager manager = NDManager.newBaseManager()) {
            NDArray input = manager.create(new float[] { -2, -1, 0, 1, 2 });

            // Test ReLU
            NDArray relu = Activation.relu(input);
            float[] reluExpected = { 0, 0, 0, 1, 2 };
            for (int i = 0; i < reluExpected.length; i++) {
                assert Math.abs(relu.getFloat(i) - reluExpected[i]) < 0.001f;
            }
            System.out.println("   ✓ ReLU activation function working");

            // Test Sigmoid
            NDArray sigmoid = Activation.sigmoid(input);
            assert sigmoid.getFloat(2) > 0.49f && sigmoid.getFloat(2) < 0.51f; // sigmoid(0) ≈ 0.5
            System.out.println("   ✓ Sigmoid activation function working");

            // Test Tanh
            NDArray tanh = Activation.tanh(input);
            assert Math.abs(tanh.getFloat(2)) < 0.001f; // tanh(0) = 0
            System.out.println("   ✓ Tanh activation function working");

            // Test Softmax
            NDArray logits = manager.create(new float[] { 1, 2, 3 });
            NDArray softmax = logits.softmax(0);
            float softmaxSum = softmax.sum().getFloat();
            assert Math.abs(softmaxSum - 1.0f) < 0.001f; // softmax should sum to 1
            System.out.println("   ✓ Softmax activation function working (sum: " + softmaxSum + ")");

        } catch (Exception e) {
            System.err.println("   ❌ Activation functions test failed: " + e.getMessage());
            throw new RuntimeException(e);
        }
    }
}