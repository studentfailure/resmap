use std::{sync::{Arc, Mutex, atomic::{AtomicUsize, Ordering}}, time::Duration};

use crate::{Builder, Fetch};

const MISSING: u32 = 0;
const BROKEN: u32 = 99;

/// The test fetchers' error. Deliberately not `Clone`, to show `Fetch::Error` needs no bounds.
#[derive(Debug, PartialEq)]
struct FetchError(u32);

fn outcome(k: u32) -> Result<Option<String>, FetchError>
{
  match k
  {
    MISSING => Ok(None),
    BROKEN => Err(FetchError(k)),
    k => Ok(Some(format!("value-{k}")))
  }
}

#[derive(Clone, Default)]
struct CountingFetch
{
  calls: Arc<AtomicUsize>
}

impl CountingFetch
{
  fn calls(&self) -> usize
  {
    self.calls.load(Ordering::SeqCst)
  }
}

impl Fetch for CountingFetch
{
  type Key = u32;
  type Value = String;
  type Error = FetchError;

  async fn fetch(&self, k: &u32) -> Result<Option<String>, FetchError>
  {
    self.calls.fetch_add(1, Ordering::SeqCst);
    outcome(*k)
  }
}

const LONG: Duration = Duration::from_secs(60);

#[tokio::test]
async fn miss_fetches_value()
{
  let fetch = CountingFetch::default();
  let map = Builder::new(fetch.clone(), LONG).build();

  assert_eq!(map.get(&1).await.unwrap().as_deref().map(String::as_str), Some("value-1"));
  assert_eq!(fetch.calls(), 1);
}

#[tokio::test]
async fn hit_does_not_refetch()
{
  let fetch = CountingFetch::default();
  let map = Builder::new(fetch.clone(), LONG).build();

  let first = map.get(&1).await.unwrap().unwrap();
  let second = map.get(&1).await.unwrap().unwrap();

  assert_eq!(fetch.calls(), 1);
  assert!(Arc::ptr_eq(&first, &second), "hit should hand out the cached Arc");
}

#[tokio::test]
async fn missing_value_is_not_cached()
{
  let fetch = CountingFetch::default();
  let map = Builder::new(fetch.clone(), LONG).build();

  assert!(map.get(&MISSING).await.unwrap().is_none());
  assert!(map.keys().await.is_empty());

  assert!(map.get(&MISSING).await.unwrap().is_none());
  assert_eq!(fetch.calls(), 2, "an Ok(None) result should be fetched again next time");
}

#[tokio::test]
async fn fetch_error_is_returned_and_not_cached()
{
  let fetch = CountingFetch::default();
  let map = Builder::new(fetch.clone(), LONG).build();

  // The caller gets the fetcher's own error type back, no downcasting.
  assert_eq!(map.get(&BROKEN).await.unwrap_err(), FetchError(BROKEN));
  assert!(map.keys().await.is_empty());

  assert!(map.get(&BROKEN).await.is_err());
  assert_eq!(fetch.calls(), 2, "an error should be fetched again next time");
}

#[tokio::test]
async fn keys_and_values_list_cached_entries()
{
  let fetch = CountingFetch::default();
  let map = Builder::new(fetch.clone(), LONG).capacity(8).build();

  for k in 1..=3
  {
    map.get(&k).await.unwrap();
  }

  let mut keys = map.keys().await;
  keys.sort();
  assert_eq!(keys, vec![1, 2, 3]);

  let mut values: Vec<String> = map.values().await.iter().map(|v| String::clone(v)).collect();
  values.sort();
  assert_eq!(values, vec!["value-1", "value-2", "value-3"]);
  assert_eq!(fetch.calls(), 3);
}

#[tokio::test]
async fn clones_share_the_cache()
{
  let fetch = CountingFetch::default();
  let map = Builder::new(fetch.clone(), LONG).build();
  let other = map.clone();

  map.get(&1).await.unwrap();
  other.get(&1).await.unwrap();

  assert_eq!(fetch.calls(), 1);
}

#[tokio::test]
async fn custom_hasher_works()
{
  type Hasher = std::hash::BuildHasherDefault<std::hash::DefaultHasher>;

  let fetch = CountingFetch::default();
  let map = Builder::new_with_hasher(fetch.clone(), LONG, Hasher::default()).build();

  assert_eq!(map.get(&7).await.unwrap().as_deref().map(String::as_str), Some("value-7"));
  map.get(&7).await.unwrap();
  assert_eq!(fetch.calls(), 1);
}

#[tokio::test(start_paused = true)]
async fn idle_entries_are_swept()
{
  let lifetime = Duration::from_millis(100);
  let fetch = CountingFetch::default();
  let map = Builder::new(fetch.clone(), lifetime).build();

  map.get(&1).await.unwrap();
  assert_eq!(map.keys().await, vec![1]);

  tokio::time::sleep(lifetime * 5).await;
  assert!(map.keys().await.is_empty(), "idle entry should have been swept");

  map.get(&1).await.unwrap();
  assert_eq!(fetch.calls(), 2, "swept entry should be fetched again");
}

#[tokio::test(start_paused = true)]
async fn reads_keep_entries_alive()
{
  let lifetime = Duration::from_millis(100);
  let fetch = CountingFetch::default();
  let map = Builder::new(fetch.clone(), lifetime).build();

  map.get(&1).await.unwrap();

  for _ in 0..25
  {
    tokio::time::sleep(lifetime / 5).await;
    map.get(&1).await.unwrap();
  }

  assert_eq!(fetch.calls(), 1, "an entry read regularly should never be swept");
}

#[tokio::test(start_paused = true)]
async fn sweeper_stops_after_map_is_dropped()
{
  let lifetime = Duration::from_millis(50);
  let handle = Arc::new(Mutex::new(None));
  let slot = Arc::clone(&handle);

  let map = Builder::new(CountingFetch::default(), lifetime)
    .spawning(move |fut| {
      let join = tokio::spawn(fut);
      let abort = join.abort_handle();
      *slot.lock().unwrap() = Some(abort);
      join
    })
    .build();

  let abort = handle.lock().unwrap().take().expect("custom spawner should have been called");
  assert!(!abort.is_finished());

  drop(map);
  
  tokio::time::sleep(lifetime * 6).await;
  assert!(abort.is_finished(), "sweeper should exit once the map is gone");
}

#[derive(Clone)]
struct SlowFetch
{
  delay: Duration,
  calls: Arc<AtomicUsize>
}

impl SlowFetch
{
  fn new(delay: Duration) -> Self
  {
    Self { delay, calls: Arc::default() }
  }

  fn calls(&self) -> usize
  {
    self.calls.load(Ordering::SeqCst)
  }
}

impl Fetch for SlowFetch
{
  type Key = u32;
  type Value = String;
  type Error = FetchError;

  async fn fetch(&self, k: &u32) -> Result<Option<String>, FetchError>
  {
    self.calls.fetch_add(1, Ordering::SeqCst);
    tokio::time::sleep(self.delay).await;
    outcome(*k)
  }
}

#[tokio::test(start_paused = true)]
async fn concurrent_misses_share_one_fetch()
{
  let fetch = SlowFetch::new(Duration::from_millis(50));
  let map = Builder::new(fetch.clone(), LONG).build();

  let (a, b, c, d) = tokio::join!(map.get(&1), map.get(&1), map.get(&1), map.get(&1));
  let [a, b, c, d] = [a, b, c, d].map(|r| r.unwrap().unwrap());

  assert_eq!(fetch.calls(), 1, "concurrent misses on one key should fetch once");
  assert!(Arc::ptr_eq(&a, &b) && Arc::ptr_eq(&a, &c) && Arc::ptr_eq(&a, &d), "every caller should get the same Arc");
}

#[tokio::test(start_paused = true)]
async fn spawned_tasks_share_one_fetch()
{
  let fetch = SlowFetch::new(Duration::from_millis(50));
  let map = Builder::new(fetch.clone(), LONG).build();
  
  let tasks: Vec<_> = (0..8)
    .map(|_| {
      let map = map.clone();
      tokio::spawn(async move { map.get(&1).await })
    })
    .collect();

  for task in tasks
  {
    assert_eq!(task.await.unwrap().unwrap().as_deref().map(String::as_str), Some("value-1"));
  }
  assert_eq!(fetch.calls(), 1);
}

#[tokio::test(start_paused = true)]
async fn concurrent_misses_on_different_keys_fetch_in_parallel()
{
  let delay = Duration::from_millis(50);
  let fetch = SlowFetch::new(delay);
  let map = Builder::new(fetch.clone(), LONG).build();

  let started = tokio::time::Instant::now();
  let (a, b) = tokio::join!(map.get(&1), map.get(&2));

  assert_eq!((a.unwrap().unwrap().as_str(), b.unwrap().unwrap().as_str()), ("value-1", "value-2"));
  assert_eq!(fetch.calls(), 2);
  assert_eq!(started.elapsed(), delay, "one key's fetch shouldn't block another's");
}

#[tokio::test(start_paused = true)]
async fn missing_value_is_refetched_by_each_waiter()
{
  let fetch = SlowFetch::new(Duration::from_millis(50));
  let map = Builder::new(fetch.clone(), LONG).build();

  let (a, b, c) = tokio::join!(map.get(&MISSING), map.get(&MISSING), map.get(&MISSING));

  assert!([a, b, c].into_iter().all(|r| r.unwrap().is_none()));
  assert_eq!(fetch.calls(), 3, "Ok(None) isn't cached, so each waiter fetches in turn");
  assert_eq!(map.inner.read().await.len(), 0, "nothing should be cached");
}

#[tokio::test(start_paused = true)]
async fn fetch_error_is_returned_to_each_waiter()
{
  let fetch = SlowFetch::new(Duration::from_millis(50));
  let map = Builder::new(fetch.clone(), LONG).build();

  let (a, b, c) = tokio::join!(map.get(&BROKEN), map.get(&BROKEN), map.get(&BROKEN));

  assert!([a, b, c].into_iter().all(|r| r.is_err()));
  assert_eq!(fetch.calls(), 3, "an error isn't cached, so each waiter fetches in turn");
  assert_eq!(map.inner.read().await.len(), 0, "nothing should be cached");
}

#[tokio::test(start_paused = true)]
async fn cancelled_fetch_inserts_nothing_and_frees_the_shard()
{
  let fetch = SlowFetch::new(Duration::from_millis(50));
  let map = Builder::new(fetch.clone(), LONG).build();

  let timed_out = tokio::time::timeout(Duration::from_millis(10), map.get(&1)).await;
  assert!(timed_out.is_err());
  assert_eq!(map.inner.read().await.len(), 0, "a cancelled fetch shouldn't leave anything in the map");

  assert_eq!(map.get(&1).await.unwrap().as_deref().map(String::as_str), Some("value-1"));
  assert_eq!(fetch.calls(), 2);
}

#[tokio::test(start_paused = true)]
async fn fetch_longer_than_lifetime_is_not_swept_mid_fetch()
{
  let lifetime = Duration::from_millis(100);
  let fetch = SlowFetch::new(lifetime * 4);
  let map = Builder::new(fetch.clone(), lifetime).build();

  assert_eq!(map.get(&1).await.unwrap().as_deref().map(String::as_str), Some("value-1"));
  assert_eq!(map.keys().await, vec![1]);
  assert_eq!(fetch.calls(), 1);
}

mod sync
{
  use super::*;
  use crate::sync::{Builder, Fetch, ResMap};

  #[derive(Clone, Default)]
  struct SyncCountingFetch
  {
    calls: Arc<AtomicUsize>
  }

  impl SyncCountingFetch
  {
    fn calls(&self) -> usize
    {
      self.calls.load(Ordering::SeqCst)
    }
  }

  impl Fetch for SyncCountingFetch
  {
    type Key = u32;
    type Value = String;
    type Error = FetchError;

    fn fetch(&self, k: &u32) -> Result<Option<String>, FetchError>
    {
      self.calls.fetch_add(1, Ordering::SeqCst);
      outcome(*k)
    }
  }

  #[test]
  fn hit_does_not_refetch()
  {
    let fetch = SyncCountingFetch::default();
    let map = Builder::new(fetch.clone(), LONG).build();

    assert_eq!(map.get(&1).unwrap().as_deref().map(String::as_str), Some("value-1"));
    map.get(&1).unwrap();
    assert_eq!(fetch.calls(), 1);
  }

  #[test]
  fn missing_value_is_not_cached()
  {
    let fetch = SyncCountingFetch::default();
    let map = Builder::new(fetch.clone(), LONG).build();

    assert!(map.get(&MISSING).unwrap().is_none());
    assert!(map.keys().is_empty());

    assert!(map.get(&MISSING).unwrap().is_none());
    assert_eq!(fetch.calls(), 2);
  }

  #[test]
  fn fetch_error_is_returned_and_not_cached()
  {
    let fetch = SyncCountingFetch::default();
    let map = Builder::new(fetch.clone(), LONG).build();

    assert_eq!(map.get(&BROKEN).unwrap_err(), FetchError(BROKEN));
    assert!(map.keys().is_empty());

    assert!(map.get(&BROKEN).is_err());
    assert_eq!(fetch.calls(), 2, "an error should be fetched again next time");
  }

  #[derive(Clone)]
  struct SyncSlowFetch
  {
    delay: Duration,
    panic_once: Arc<std::sync::atomic::AtomicBool>,
    calls: Arc<AtomicUsize>
  }

  impl SyncSlowFetch
  {
    fn new(delay: Duration) -> Self
    {
      Self { delay, panic_once: Arc::default(), calls: Arc::default() }
    }

    fn calls(&self) -> usize
    {
      self.calls.load(Ordering::SeqCst)
    }
  }

  impl Fetch for SyncSlowFetch
  {
    type Key = u32;
    type Value = String;
    type Error = FetchError;

    fn fetch(&self, k: &u32) -> Result<Option<String>, FetchError>
    {
      self.calls.fetch_add(1, Ordering::SeqCst);
      if self.panic_once.swap(false, Ordering::SeqCst)
      {
        panic!("fetch failed hard");
      }
      std::thread::sleep(self.delay);
      outcome(*k)
    }
  }

  fn get_on_threads(map: &ResMap<SyncSlowFetch>, key: u32, threads: usize) -> Vec<Result<Option<Arc<String>>, FetchError>>
  {
    let barrier = Arc::new(std::sync::Barrier::new(threads));
    let handles: Vec<_> = (0..threads)
      .map(|_| {
        let map = map.clone();
        let barrier = Arc::clone(&barrier);
        std::thread::spawn(move || {
          barrier.wait();
          map.get(&key)
        })
      })
      .collect();
    handles.into_iter().map(|h| h.join().unwrap()).collect()
  }

  #[test]
  fn threads_share_one_fetch()
  {
    let fetch = SyncSlowFetch::new(Duration::from_millis(50));
    let map = Builder::new(fetch.clone(), LONG).build();

    let results: Vec<_> = get_on_threads(&map, 1, 8).into_iter().map(|r| r.unwrap().unwrap()).collect();

    assert_eq!(fetch.calls(), 1, "concurrent misses on one key should fetch once");
    assert!(results.iter().all(|r| Arc::ptr_eq(r, &results[0])), "every thread should get the same Arc");
  }

  #[test]
  fn missing_value_is_refetched_by_each_waiting_thread()
  {
    let fetch = SyncSlowFetch::new(Duration::from_millis(20));
    let map = Builder::new(fetch.clone(), LONG).build();

    let results = get_on_threads(&map, MISSING, 3);

    assert!(results.into_iter().all(|r| r.unwrap().is_none()));
    assert_eq!(fetch.calls(), 3, "Ok(None) isn't cached, so each waiter fetches in turn");
    assert!(map.keys().is_empty());
  }

  #[test]
  fn fetch_error_is_returned_to_each_waiting_thread()
  {
    let fetch = SyncSlowFetch::new(Duration::from_millis(20));
    let map = Builder::new(fetch.clone(), LONG).build();

    let results = get_on_threads(&map, BROKEN, 3);

    assert!(results.iter().all(Result::is_err));
    assert_eq!(fetch.calls(), 3, "an error isn't cached, so each waiter fetches in turn");
    assert!(map.keys().is_empty());
  }

  #[test]
  fn panicking_fetch_does_not_poison_the_shard()
  {
    let fetch = SyncSlowFetch::new(Duration::ZERO);
    fetch.panic_once.store(true, Ordering::SeqCst);
    let map = Builder::new(fetch.clone(), LONG).build();

    let worker = map.clone();
    let panicked = std::thread::spawn(move || worker.get(&1)).join();
    assert!(panicked.is_err(), "the first fetch should have panicked");

    assert_eq!(map.get(&1).unwrap().as_deref().map(String::as_str), Some("value-1"));
    assert_eq!(fetch.calls(), 2);
  }

  #[test]
  fn idle_entries_are_swept()
  {
    let lifetime = Duration::from_millis(100);
    let fetch = SyncCountingFetch::default();
    let map = Builder::new(fetch.clone(), lifetime).build();

    map.get(&1).unwrap();
    std::thread::sleep(lifetime * 5);

    assert!(map.keys().is_empty(), "idle entry should have been swept");
  }
}
