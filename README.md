# Java AI Project

This is a Maven-based Java project for AI development.

## Project Structure

```
Java_AI/
├── pom.xml                 # Maven configuration file
├── src/
│   ├── main/
│   │   ├── java/
│   │   │   └── com/example/
│   │   │       └── Main.java
│   │   └── resources/      # Application resources
│   └── test/
│       ├── java/
│       │   └── com/example/
│       │       └── MainTest.java
│       └── resources/      # Test resources
```

## Prerequisites

- Java 11 or higher
- Maven 3.6 or higher

## Building the Project

To compile the project:
```bash
mvn compile
```

To run tests:
```bash
mvn test
```

To package the application:
```bash
mvn package
```

## Running the Application

After building, you can run the Java AI Application using Maven:

```bash
# Main application with all demos and verification tests
mvn compile exec:java

# Or specify the main class explicitly
mvn compile exec:java -Dexec.mainClass="com.javaai.JavaAIApplication"

# Run ML examples separately  
mvn compile exec:java -Dexec.mainClass="com.javaai.MLExamples"
```

For direct execution (requires manual classpath setup):
```bash
java -cp "target/classes;[full-classpath]" com.javaai.JavaAIApplication
```

## Package Structure

- `com.javaai.JavaAIApplication` - Main entry point with DJL demos and verification
- `com.javaai.DJLVerification` - Utility class for testing DJL functionality  
- `com.javaai.MLExamples` - Advanced machine learning examples with pre-trained models

## Dependencies

- **JUnit 5**: For unit testing
- **SLF4J**: For logging API
- **Logback**: For logging implementation

## Development

This project is set up with:
- Java 11 compilation target
- UTF-8 encoding
- Standard Maven directory structure
- Basic logging configuration
- JUnit 5 test framework

Feel free to add your AI-related dependencies and code to this foundation!