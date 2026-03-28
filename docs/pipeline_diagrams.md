# Triagegeist Pipeline Diagrams

## Flowchart
```mermaid
flowchart LR
    A["Raw CSV Files"] --> B["Canonical Data Loader"]
    B --> C["Join complaints and history"]
    C --> D["Clinical feature engineering"]
    D --> E["Complaint memory lookup"]
    D --> F["Word TF-IDF logistic"]
    D --> G["Char TF-IDF logistic"]
    D --> H["CatBoost structured model"]
    D --> I["Optional LightGBM structured model"]
    E --> J["OOF probability blocks"]
    F --> J
    G --> J
    H --> J
    I --> J
    J --> K["Lookup-state route builder"]
    K --> L["Route-aware blend search"]
    L --> M["Argmax vs threshold decision"]
    M --> N["Deterministic exact override"]
    N --> O["submission.csv"]
    M --> P["OOF audit artifacts"]
```

## State Machine
```mermaid
stateDiagram-v2
    [*] --> LoadData
    LoadData --> ValidateSchema
    ValidateSchema --> EngineerFeatures
    ValidateSchema --> Failed : schema mismatch
    EngineerFeatures --> TrainBaseModels
    TrainBaseModels --> BuildLookupRoutes
    BuildLookupRoutes --> SearchGlobalBlend
    SearchGlobalBlend --> SearchRouteBlends
    SearchRouteBlends --> ChoosePredictionStrategy
    ChoosePredictionStrategy --> ApplyExactOverride
    ApplyExactOverride --> WriteArtifacts
    WriteArtifacts --> Completed
    Failed --> [*]
    Completed --> [*]
```

## Sequence Diagram
```mermaid
sequenceDiagram
    participant Runner as run_competitive_pipeline.py
    participant Loader as data.py
    participant Features as features.py
    participant Ensemble as modeling.py
    participant Metrics as metrics.py
    participant Artifacts as artifacts/

    Runner->>Loader: load_competition_tables(data_dir)
    Loader-->>Runner: train/test/complaints/history/sample submission
    Runner->>Loader: assemble_competition_frames()
    Loader-->>Runner: merged train and test frames
    Runner->>Features: engineer_features(train/test)
    Features-->>Runner: feature-enriched frames
    Runner->>Ensemble: fit(train_features, test_features)
    Ensemble->>Ensemble: build complaint-memory lookups
    Ensemble->>Ensemble: assign lookup-state blend routes
    Ensemble->>Ensemble: search global and route-specific weights
    Ensemble->>Metrics: optimize_ordinal_thresholds(oof_probs)
    Metrics-->>Ensemble: thresholds
    Ensemble->>Ensemble: choose argmax or thresholds with safety penalty
    Ensemble->>Ensemble: apply deterministic exact override on test rows
    Ensemble-->>Runner: predictions, metrics, importances, review tables
    Runner->>Artifacts: write submission and audit files
```

## Data Flow
```mermaid
flowchart TD
    A["train.csv"] --> E["Merged train frame"]
    B["test.csv"] --> F["Merged test frame"]
    C["chief_complaints.csv"] --> E
    C --> F
    D["patient_history.csv"] --> E
    D --> F
    E --> G["Engineered train features"]
    F --> H["Engineered test features"]
    G --> I["OOF memory, text, and structured probabilities"]
    H --> J["Test memory, text, and structured probabilities"]
    I --> K["Lookup-state route assignment"]
    J --> K
    K --> L["Route-aware probability blend"]
    L --> M["Strategy selection and exact override"]
    M --> N["submission.csv"]
    M --> O["group_metrics.csv"]
    M --> P["oof_predictions.csv"]
```
