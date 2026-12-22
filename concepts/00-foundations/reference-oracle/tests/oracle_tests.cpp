// The oracle itself must be obviously right: check it on hand-computed cases.
#include "nc/oracle.hpp"
#include "nc/test.hpp"

using namespace nc::oracle;

NC_TEST(percentile_hand_computed) {
  std::vector<uint64_t> v = {50, 10, 40, 20, 30};  // sorted: 10 20 30 40 50
  NC_CHECK_EQ(exact_percentile_ppm(v, 0), 10u);          // rank clamps up to 1
  NC_CHECK_EQ(exact_percentile_ppm(v, 200000), 10u);     // 20% of 5 = rank 1
  NC_CHECK_EQ(exact_percentile_ppm(v, 200001), 20u);     // just above 20% -> rank 2
  NC_CHECK_EQ(exact_percentile_ppm(v, 500000), 30u);     // 50% of 5 = 2.5 -> rank 3
  NC_CHECK_EQ(exact_percentile_ppm(v, 1000000), 50u);    // 100% -> last
  NC_CHECK_EQ(exact_percentile_ppm({}, 500000), 0u);     // empty
}

NC_TEST(decimal_hand_computed) {
  NC_CHECK_EQ(*decimal_to_e8("27000.5"), 2700050000000LL);
  NC_CHECK_EQ(*decimal_to_e8("0.99911"), 99911000LL);
  NC_CHECK_EQ(*decimal_to_e8("311.0"), 31100000000LL);
  NC_CHECK_EQ(*decimal_to_e8("5"), 500000000LL);
  NC_CHECK_EQ(*decimal_to_e8(".5"), 50000000LL);
  NC_CHECK_EQ(*decimal_to_e8("0.00000001"), 1LL);
  NC_CHECK(!decimal_to_e8("").has_value());
  NC_CHECK(!decimal_to_e8("1.2.3").has_value());
  NC_CHECK(!decimal_to_e8("abc").has_value());
  NC_CHECK(!decimal_to_e8("-1").has_value());
  NC_CHECK(!decimal_to_e8("0.123456789").has_value());  // 9 decimals
}

NC_TEST(sort_merge_hand_computed) {
  std::vector<std::vector<Key>> lists = {{{1, 0, 5}, {3, 0, 6}}, {{1, 1, 9}, {2, 1, 10}}};
  auto m = sort_merge(lists);
  NC_CHECK_EQ(m.size(), 4u);
  NC_CHECK(m[0] == Key(1, 0, 5));
  NC_CHECK(m[1] == Key(1, 1, 9));
  NC_CHECK(m[2] == Key(2, 1, 10));
  NC_CHECK(m[3] == Key(3, 0, 6));
}

NC_TEST(decimal_scientific_hand_computed) {
  NC_CHECK_EQ(*decimal_to_e8("8.68E-4"), 86800LL);
  NC_CHECK_EQ(*decimal_to_e8("1E5"), 10000000000000LL);
  NC_CHECK_EQ(*decimal_to_e8("1.5e+2"), 15000000000LL);
  NC_CHECK_EQ(*decimal_to_e8("5E-8"), 5LL);
  NC_CHECK_EQ(*decimal_to_e8("0.0000000100"), 1LL);
  NC_CHECK(!decimal_to_e8("5E-9").has_value());
  NC_CHECK(!decimal_to_e8("1e").has_value());
  NC_CHECK(!decimal_to_e8("e5").has_value());
  NC_CHECK(!decimal_to_e8("1e10").has_value());
}
