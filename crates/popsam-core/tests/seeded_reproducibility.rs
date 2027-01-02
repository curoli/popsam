use popsam_core::{run_election, ElectionConfig, EmbeddedTextInput};

#[test]
fn seeded_ties_and_batch_elimination_preserve_full_result() {
    // All similarities tie; seed also creates a tied elimination boundary
    // in the third reported round. The fixture was captured using Rand 0.9.5
    // and rand_chacha 0.9.0, before the coordinated migration.
    let inputs = (0..12)
        .map(|i| EmbeddedTextInput {
            id: format!("c{i:02}"),
            text: Some(format!("synthetic {i}")),
            embedding: vec![1.0, 0.0],
        })
        .collect();
    let result = run_election(
        inputs,
        ElectionConfig {
            report_last_k: 4,
            elimination_fraction: 0.5,
            random_seed: 1_234_567_890_123_456_789,
        },
    )
    .unwrap();

    let expected: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/seeded-election-rand09.json")).unwrap();
    // Includes ordered representatives, the full ranking, votes and both
    // displayed round indices and historical best full-election round indices.
    assert_eq!(serde_json::to_value(result).unwrap(), expected);
}
