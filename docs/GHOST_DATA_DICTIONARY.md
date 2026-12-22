# Ghost Population Data Dictionary (`ghost_population`)

## Source Archive Tables (`PS2_THE_GHOST_POPULATION_Datasets_Final.zip`)

| File | Primary Key | Key Columns |
| --- | --- | --- |
| `sites.csv` | `site_id` | `region`, `elevation_m`, `initial_canopy`, `initial_isolation`, `audit_cost` |
| `species.csv` | `species_id` | `guild`, `audio_suitability`, `camera_suitability`, `conservation_weight` |
| `habitat_by_wave.csv` | `(site_id, wave)` | `canopy_fraction`, `fragmentation`, `disturbance_index`, `water_availability` |
| `surveys.csv` | `survey_id` | `site_id`, `wave`, `replicate`, `modality`, `scheduled_minutes`, `active_minutes`, `noise_index`, `obstruction_index`, `rain_index`, `firmware`, `time_of_day` |
| `detector_outputs.csv` | `(survey_id, species_id)` | `reported_detection`, `model_score`, `event_count` |
| `reference_occupancy.csv` | `(site_id, species_id, wave)` | `occupied` (CAL sites only; isolated from features) |

## Feature Grid (`features_grid.json`, 1 row per `site_id, species_id, wave`)

- **Identifiers & metadata:** `site_id`, `region`, `split` (`CAL`/`BLIND`), `species_id`, `guild`, `wave`, `conservation_weight`, `audio_suitability`, `camera_suitability`, `elevation_m`, `initial_isolation`, `audit_cost`
- **Effort & coverage:** `total_scheduled_surveys`, `valid_operational_surveys`, `failed_surveys`, `missing_observation_count`, `total_scheduled_minutes`, `total_active_minutes`, `operational_effort_ratio`
- **Detection statistics:** `valid_detection_count`, `positive_detection_count`, `detection_rate`, `mean_valid_model_score`, `max_valid_model_score`, `event_count_sum`, `event_count_mean`
- **Modality-specific detection:** `audio_valid_detections`, `audio_positive_detections`, `audio_detection_rate`, `camera_valid_detections`, `camera_positive_detections`, `camera_detection_rate`
- **Environmental & habitat context:** `noise_index_mean`, `obstruction_index_mean`, `rain_index_mean`, `firmware_distribution`, `time_of_day_distribution`, `canopy_fraction`, `fragmentation`, `disturbance_index`, `water_availability`
- **Quality & missingness:** `quality_issue_count`, `missingness_indicators`
