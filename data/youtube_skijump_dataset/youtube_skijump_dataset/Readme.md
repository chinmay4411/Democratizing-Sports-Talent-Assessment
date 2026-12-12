# YouTube Skijump Dataset

## Download

This dataset consists of images from 10 publicly available videos of skijump competitions on YouTube. The links of the videos are listed in the ```video_download_links.txt``` file. Download these videos in order to retrieve the images for this dataset. Keypoint annotations and segmentation masks are included in this download package.

## Annotations

This dataset contains keypoint annotations made by hand and some segmentations masks that are only partly correct and mostly automatically retrieved. The dataset contains 2867 annotated images and is split into train/test/val subsets with 2159, 560 and 148 images, resprectively. The train and validation annotations are included in this download package. If you are interested in the test annotations as well, contact the chair via E-Mail (the currently responsible person is indicated [here](https://www.uni-augsburg.de/de/fakultaet/fai/informatik/prof/mmc/research/datensatze/)).

### Keypoints

In the ```keypoints``` folder, you can find the annotations belonging to the train, test and val split. The annotations of each subset are contained in a ```csv``` file With the following columns:

* event: The id of the video. The video ids can be found in the file ```video_indices.txt```.
* frame_num: The frame number of the image. Frames are 0-indexed.
* athlete: The name of the athlete, retrieved from the video footage.
* slowmotion: Boolean value indicating if the image belongs to a slowmotion replay or not.
* keypoint coordinates: 2D image coordinates from head, r. shoulder, r. elbow, r. hand, l. shoulder, l. elbow, l. hand, r. hip, r. knee, r. ankle, l. hip, l. knee, l. ankle, r. ski tip, r. ski tail, l. ski tip, l. ski tail and their visibility (0: invisible, 1: occluded, 2: visible)

The dataset splits are created such that each athlete is only contained in one split.

### Segmentation masks

The ```segmentations``` folder contains all available segmentation masks. Most of them are automatically generated as described in our paper. These segmentation masks are only partly correct. This means that the segmentations for some body parts are wrong, incomplete or missing. The segmentation masks are named ```<video_id>.(<frame_number>).png```. The masks are of full image size. The ids of the body parts contained are the following:
* background: 0
* head: 1
* torso: 2
* l_uarm: 3
* r_uarm: 4
* l_farm: 5
* r_farm: 6
* l_hand: 7
* r_hand: 8
* l_thigh: 9
* r_thigh: 10
* l_lleg: 11
* r_lleg: 12
* l_foot: 13
* r_foot: 14
* l_ski: 15
* r_ski: 16 

All masks are scaled by a factor of 10 so that the masks are visible by simply opening the mask image file. Hence, you need to divide all values by 10 before applying the ids. 


## License

If you are using this dataset, please cite the following paper

```
@InProceedings{ludwig2023arbitrary_kps,
	title		= {Detecting Arbitrary Keypoints on Limbs and Skis with Sparse Partly Correct Segmentation Masks},
	author		= {Ludwig, Katja and Kienzle, Daniel and Lorenz, Julian and Lienhart, Rainer},
	booktitle 	= {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
	month     	= {January},
	year      	= {2023},
}
```
