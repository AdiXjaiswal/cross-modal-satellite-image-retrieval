## Background
- Earth observation programmes such as Sentinel-1 (SAR), Sentinel-2 (optical), and various commercial constellations generate petabytes of satellite imagery every day. These sensors differ fundamentally in how they capture the Earth's surface: optical sensors record passive reflected sunlight in visible and near-infrared bands, while SAR sensors are active systems that transmit microwave pulses and record the backscattered signal, making them usable at night and through cloud cover.
- Because the two modalities encode very different physical phenomena, a scene that looks visually similar in optical imagery can appear completely different in SAR imagery, and vice versa. This heterogeneity gap makes it difficult to build a single retrieval system that can search across both types of data.

## Project Overview
- Cross-Modal Satellite Image Retrieval, will allow a user to upload or select a query
satellite image (optical or SAR) and retrieve the Top-K most similar images from the opposite modality (or
the same modality) stored in a vector database.