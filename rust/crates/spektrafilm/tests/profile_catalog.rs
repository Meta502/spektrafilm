use std::collections::BTreeSet;

use spektrafilm::{list_profiles, load_profile, profiles_catalog, ProfileCatalog};

/// Golden JSON for the JNI catalog contract, updated as stocks are added.
const GOLDEN: &str = include_str!("../../../tests/fixtures/profiles/profile_catalog.json");

fn slugs(catalog: &ProfileCatalog) -> Vec<&str> {
    catalog
        .films
        .iter()
        .chain(&catalog.prints)
        .map(|entry| entry.slug.as_str())
        .collect()
}

#[test]
fn every_bundled_profile_is_classified() {
    let catalog = profiles_catalog();
    let classified: BTreeSet<&str> = slugs(&catalog).into_iter().collect();
    let bundled: BTreeSet<String> = list_profiles().into_iter().collect();

    assert_eq!(
        classified,
        bundled.iter().map(String::as_str).collect::<BTreeSet<_>>(),
        "every bundled profile belongs to exactly one catalog list"
    );
    assert_eq!(
        slugs(&catalog).len(),
        bundled.len(),
        "no bundled profile is listed twice"
    );
}

#[test]
fn films_and_prints_partition_by_stage() {
    let catalog = profiles_catalog();

    assert!(!catalog.films.is_empty(), "films classification is empty");
    assert!(!catalog.prints.is_empty(), "prints classification is empty");
    for entry in &catalog.films {
        assert_eq!(
            entry.stage, "filming",
            "{} is not a filming stock",
            entry.slug
        );
    }
    for entry in &catalog.prints {
        assert_eq!(
            entry.stage, "printing",
            "{} is not a printing stock",
            entry.slug
        );
    }
    for entry in catalog.films.iter().chain(&catalog.prints) {
        assert_eq!(
            entry.is_positive,
            entry.kind == "positive",
            "{} positivity flag disagrees with its type",
            entry.slug
        );
    }
}

#[test]
fn positive_stocks_match_the_profile_itself() {
    let catalog = profiles_catalog();
    let catalog_positives: BTreeSet<&str> = catalog
        .films
        .iter()
        .chain(&catalog.prints)
        .filter(|entry| entry.is_positive)
        .map(|entry| entry.slug.as_str())
        .collect();
    let profile_positives: BTreeSet<String> = list_profiles()
        .into_iter()
        .filter(|slug| load_profile(slug).unwrap().is_positive())
        .collect();

    assert_eq!(
        catalog_positives,
        profile_positives
            .iter()
            .map(String::as_str)
            .collect::<BTreeSet<_>>(),
        "catalog positivity must agree with Profile::is_positive()"
    );
}

#[test]
fn catalog_serializes_like_the_pinned_jni_golden() {
    let catalog = profiles_catalog();
    let json = serde_json::json!({
        "ok": true,
        "films": catalog.films,
        "prints": catalog.prints,
    })
    .to_string();

    // Key order is not part of the contract (Java reads `JSONObject` by name)
    // and varies with `serde_json/preserve_order` feature unification, so pin
    // the structure and values instead of the byte sequence.
    let actual: serde_json::Value = serde_json::from_str(&json).unwrap();
    let expected: serde_json::Value = serde_json::from_str(GOLDEN).unwrap();
    assert_eq!(actual, expected);
}
