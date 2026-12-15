package minicpbp.examples;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Builds a DFA recognizing binary strings that match a Nonogram run-length clue.
 */
public final class NonogramDFA {

    public static final class Dfa {
        public final int[][] transitionFct; // [nbStates][2] — value 0 or 1; -1 means no transition
        public final int initialState;      // always 0
        public final List<Integer> finalStates;

        Dfa(int[][] t, int s, List<Integer> f) {
            this.transitionFct = t;
            this.initialState = s;
            this.finalStates = f;
        }
    }

    private static final ConcurrentHashMap<List<Integer>, Dfa> CACHE = new ConcurrentHashMap<>();

    private NonogramDFA() {}

    /**
     * Build (or fetch from cache) the DFA for a clue.
     *
     * @param paddedClue the run-length clue with trailing zeros allowed
     */
    public static Dfa forClue(int[] paddedClue) {
        List<Integer> key = stripAndKey(paddedClue);
        return CACHE.computeIfAbsent(key, NonogramDFA::build);
    }

    private static List<Integer> stripAndKey(int[] padded) {
        int end = padded.length;
        while (end > 0 && padded[end - 1] == 0) end--;
        List<Integer> key = new ArrayList<>(end);
        for (int i = 0; i < end; i++) key.add(padded[i]);
        return key;
    }

    private static Dfa build(List<Integer> clue) {
        final int m = clue.size();

        // Empty clue: single state, accepts only 0s.
        if (m == 0) {
            int[][] t = new int[1][2];
            t[0][0] = 0;
            t[0][1] = -1;
            return new Dfa(t, 0, Arrays.asList(0));
        }

        // Count states: 1 (pre) + Σ k_i (in-run) + (m-1) (gaps) + 1 (post).
        int sumK = 0;
        for (int k : clue) sumK += k;
        int nbStates = 1 + sumK + (m - 1) + 1;

        int[][] t = new int[nbStates][2];
        for (int[] row : t) Arrays.fill(row, -1);

        // State 0 (pre) absorbs leading 0s; a 1 enters the first run.
        int pre = 0;
        t[pre][0] = pre;
        int s = 1;
        t[pre][1] = s;

        for (int i = 0; i < m; i++) {
            int k = clue.get(i);
            // We're at state s = first in-run state of run (i+1). Already entered (reading 1).
            // Add k-1 more 1-transitions inside this run.
            for (int j = 1; j < k; j++) {
                t[s][1] = s + 1;
                s++;
            }
            // s is now the last in-run state of run (i+1): the run is complete, so only a 0 may follow.
            if (i < m - 1) {
                int gap = s + 1;
                t[s][0] = gap;
                // gap absorbs 0s, takes a 1 into the first in-run state of the next run.
                t[gap][0] = gap;
                t[gap][1] = gap + 1;
                s = gap + 1; // first in-run state of next run
            } else {
                // Last run: a 0 leads to the post state, which absorbs trailing 0s.
                // The line may end right after the last run or in post, so both are accepting.
                int post = s + 1;
                t[s][0] = post;
                t[post][0] = post;
                // post[1] stays -1: no more 1s allowed.
                return new Dfa(t, 0, Arrays.asList(s, post));
            }
        }

        throw new IllegalStateException();
    }
}
