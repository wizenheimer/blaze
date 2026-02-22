package blaze

import (
	"reflect"
	"testing"
)

func TestUnicodeCodePointTokenizer(t *testing.T) {
	got := UnicodeCodePointTokenizer("你好，世界 123")
	want := []string{"你", "好", "世", "界", "1", "2", "3"}

	if !reflect.DeepEqual(got, want) {
		t.Fatalf("UnicodeCodePointTokenizer() = %v, want %v", got, want)
	}
}

func TestInvertedIndex_RankBM25_CJKCodePointTokenizer(t *testing.T) {
	idx := NewInvertedIndexWithAnalyzer(DefaultCJKConfig())
	idx.Index(1, "你好，世界")

	results := idx.RankBM25("好", 10)
	if len(results) != 1 {
		t.Fatalf("RankBM25() returned %d results, want 1", len(results))
	}
	if results[0].DocID != 1 {
		t.Fatalf("RankBM25() first result docID = %d, want 1", results[0].DocID)
	}
}

func TestQueryBuilder_Term_UsesIndexAnalyzerConfig(t *testing.T) {
	idx := NewInvertedIndexWithAnalyzer(DefaultCJKConfig())
	idx.Index(1, "你好，世界")

	results := NewQueryBuilder(idx).Term("好").Execute()
	if results.GetCardinality() != 1 {
		t.Fatalf("QueryBuilder.Term() cardinality = %d, want 1", results.GetCardinality())
	}
	if !results.Contains(uint32(1)) {
		t.Fatal("QueryBuilder.Term() missing doc 1")
	}
}
