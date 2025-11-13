# Dataset Setup Instructions

## Dogs vs Cats Dataset

This project uses the **Microsoft Cats vs Dogs Dataset** for training image classification models.

### Download Instructions

1. **Visit Kaggle Dataset Page**
   
   Go to: [https://www.kaggle.com/datasets/shaunthesheep/microsoft-catsvsdogs-dataset](https://www.kaggle.com/datasets/shaunthesheep/microsoft-catsvsdogs-dataset)

2. **Download the Dataset**
   
   - You'll need a Kaggle account (free to create)
   - Click the **"Download"** button to download `archive.zip` (~850 MB)
   - Alternatively, use Kaggle API:
     ```bash
     kaggle datasets download -d shaunthesheep/microsoft-catsvsdogs-dataset
     ```

3. **Extract the Dataset**
   
   - Extract the downloaded `archive.zip` file
   - You should see a `PetImages` folder containing:
     - `Cat/` - ~12,500 cat images
     - `Dog/` - ~12,500 dog images

4. **Organize the Dataset**
   
   Create the following folder structure in your project:
   ```
   Java_AI/
   ├── Data/
   │   └── dogs-vs-cats/
   │       └── train/
   │           ├── cat.0.jpg
   │           ├── cat.1.jpg
   │           ├── ...
   │           ├── dog.0.jpg
   │           ├── dog.1.jpg
   │           └── ...
   ```

   **Option A: Manual Setup**
   ```bash
   # Create directory structure
   mkdir -p Data/dogs-vs-cats/train
   
   # Copy and rename files (PowerShell)
   cd PetImages
   Get-ChildItem Cat | ForEach-Object -Begin { $i=0 } -Process { 
       Copy-Item $_.FullName -Destination "../Data/dogs-vs-cats/train/cat.$i.jpg"
       $i++
   }
   
   Get-ChildItem Dog | ForEach-Object -Begin { $i=0 } -Process { 
       Copy-Item $_.FullName -Destination "../Data/dogs-vs-cats/train/dog.$i.jpg"
       $i++
   }
   ```

   **Option B: Python Script**
   ```python
   import os
   import shutil
   from pathlib import Path

   # Create target directory
   target_dir = Path("Data/dogs-vs-cats/train")
   target_dir.mkdir(parents=True, exist_ok=True)

   # Copy cat images
   cat_source = Path("PetImages/Cat")
   for i, img in enumerate(cat_source.glob("*.jpg")):
       shutil.copy(img, target_dir / f"cat.{i}.jpg")

   # Copy dog images
   dog_source = Path("PetImages/Dog")
   for i, img in enumerate(dog_source.glob("*.jpg")):
       shutil.copy(img, target_dir / f"dog.{i}.jpg")
   
   print(f"Copied {len(list(target_dir.glob('cat.*.jpg')))} cat images")
   print(f"Copied {len(list(target_dir.glob('dog.*.jpg')))} dog images")
   ```

5. **Verify the Setup**
   
   Your `Data` folder should now contain:
   ```
   Data/
   └── dogs-vs-cats/
       └── train/
           ├── cat.0.jpg
           ├── cat.1.jpg
           ├── cat.2.jpg
           ├── ...
           ├── cat.12499.jpg
           ├── dog.0.jpg
           ├── dog.1.jpg
           ├── dog.2.jpg
           ├── ...
           └── dog.12499.jpg
   ```

   Total files: ~25,000 images (12,500 cats + 12,500 dogs)

### Dataset Information

- **Total Images**: ~25,000
- **Classes**: 2 (Cat, Dog)
- **Image Format**: JPG
- **Image Sizes**: Variable (will be resized during training)
- **Source**: Microsoft Research
- **License**: See Kaggle dataset page for licensing information

### Training Configuration

The `DogsCatsDataset` class will automatically:
- Load images from `Data/dogs-vs-cats/train/`
- Extract labels from filenames (`cat.*.jpg` = 0, `dog.*.jpg` = 1)
- Split into training (80%) and validation (20%) sets
- Resize images to specified dimensions (64x64, 128x128, etc.)
- Normalize pixel values to [0, 1]
- Shuffle and batch the data

### Notes

- The `Data/` folder is excluded from Git (see `.gitignore`)
- Dataset size: ~850 MB
- Some images may be corrupted - the loader will skip them automatically
- First training run may take time as images are preprocessed

### Troubleshooting

**Issue**: "Dataset not found" error
- **Solution**: Ensure the path is `Data/dogs-vs-cats/train/` with images following the `cat.*.jpg` and `dog.*.jpg` naming pattern

**Issue**: Training is very slow
- **Solution**: Start with smaller image size (64x64) or reduce the dataset size for testing

**Issue**: Out of memory errors
- **Solution**: Reduce batch size in `JavaAIApplication.java` from 32 to 16 or 8
