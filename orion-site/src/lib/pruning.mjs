// Copyright (c) Chanchunhou. All rights reserved. Licensed under the MIT License.
// AB is always shortest. D survives both tests over the permitted range.
export function prune(height, alpha) {
  const ac = Math.hypot(2, height);
  return { ac, discard: alpha * height <= ac };
}
