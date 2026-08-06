"""
Unit tests for the super-resolution models
"""

import unittest
import torch
import numpy as np
from models.sr_model import MultiImageSuperResolution, EnhancedMultiImageSR

class TestSuperResolutionModels(unittest.TestCase):
    """Test cases for SR models"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.basic_model = MultiImageSuperResolution(upscale_factor=2)
        self.enhanced_model = EnhancedMultiImageSR(upscale_factor=2)
        self.test_image = torch.randn(1, 3, 64, 64)
        
    def test_basic_model_output_shape(self):
        """Test basic model output shape"""
        output = self.basic_model([self.test_image])
        self.assertEqual(output.shape, (1, 3, 128, 128))
        
    def test_enhanced_model_output_shape(self):
        """Test enhanced model output shape"""
        output = self.enhanced_model([self.test_image])
        self.assertEqual(output.shape, (1, 3, 128, 128))
        
    def test_basic_model_value_range(self):
        """Test basic model outputs values in [0, 1]"""
        output = self.basic_model([self.test_image])
        self.assertTrue((output >= 0).all())
        self.assertTrue((output <= 1).all())
        
    def test_enhanced_model_value_range(self):
        """Test enhanced model outputs values in [0, 1]"""
        output = self.enhanced_model([self.test_image])
        self.assertTrue((output >= 0).all())
        self.assertTrue((output <= 1).all())
        
    def test_multi_image_input_basic(self):
        """Test basic model with multiple images"""
        images = [torch.randn(1, 3, 64, 64) for _ in range(3)]
        output = self.basic_model(images)
        self.assertEqual(output.shape, (1, 3, 128, 128))
        
    def test_multi_image_input_enhanced(self):
        """Test enhanced model with multiple images"""
        images = [torch.randn(1, 3, 64, 64) for _ in range(3)]
        output = self.enhanced_model(images)
        self.assertEqual(output.shape, (1, 3, 128, 128))
        
    def test_different_upscale_factors(self):
        """Test models with different upscale factors"""
        for factor in [1, 2, 3, 4]:
            basic = MultiImageSuperResolution(upscale_factor=factor)
            enhanced = EnhancedMultiImageSR(upscale_factor=factor)
            
            output_basic = basic([self.test_image])
            output_enhanced = enhanced([self.test_image])
            
            expected_size = 64 * factor
            self.assertEqual(output_basic.shape, (1, 3, expected_size, expected_size))
            self.assertEqual(output_enhanced.shape, (1, 3, expected_size, expected_size))

class TestImageProcessing(unittest.TestCase):
    """Test cases for image processing functions"""
    
    def test_preprocess_image(self):
        """Test image preprocessing"""
        from utils.image_processing import preprocess_image
        
        # Create dummy image
        dummy_img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        
        # Preprocess
        tensor = preprocess_image(dummy_img)
        
        # Check shape
        self.assertEqual(tensor.shape, (1, 3, 100, 100))
        
        # Check value range
        self.assertTrue((tensor >= 0).all())
        self.assertTrue((tensor <= 1).all())
        
    def test_postprocess_image(self):
        """Test image postprocessing"""
        from utils.image_processing import postprocess_image
        
        # Create dummy tensor
        dummy_tensor = torch.rand(1, 3, 100, 100)
        
        # Postprocess
        img = postprocess_image(dummy_tensor)
        
        # Check shape
        self.assertEqual(img.shape, (100, 100, 3))
        
        # Check dtype
        self.assertEqual(img.dtype, np.uint8)
        
        # Check value range
        self.assertTrue((img >= 0).all())
        self.assertTrue((img <= 255).all())

if __name__ == '__main__':
    unittest.main()